"""LaMini-Flan-T5 abstractive summarization service optimized for <10s CPU inference and LRU caching."""

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.config import settings
from app.schemas import SummaryLength
from app.services.preprocess import (
    chunk_text,
    distill_long_transcript,
    filter_boilerplate_sentences,
    trim_incomplete_sentence,
)

logger = logging.getLogger(__name__)

# Generation parameter profiles tuned for fast (<10s), informative summaries
LENGTH_CONFIGS = {
    SummaryLength.SHORT: {"min_length": 25, "max_new_tokens": 65},
    SummaryLength.MEDIUM: {"min_length": 55, "max_new_tokens": 135},
    SummaryLength.DETAILED: {"min_length": 80, "max_new_tokens": 165},
}


class LRUCache:
    """Thread-safe In-Memory Least Recently Used (LRU) Cache."""

    def __init__(self, capacity: int = 128):
        self.capacity = capacity
        self.cache: OrderedDict[Tuple[Any, ...], Dict[str, Any]] = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        """Retrieve cached entry and move to end if present."""
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None

    def put(self, key: Tuple[Any, ...], value: Dict[str, Any]) -> None:
        """Insert or update entry, evicting oldest item if over capacity."""
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            self.cache[key] = value
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)

    def clear(self) -> None:
        """Clear all cached entries."""
        with self.lock:
            self.cache.clear()

    def __len__(self) -> int:
        with self.lock:
            return len(self.cache)


class SummarizerService:
    """Singleton service managing Hugging Face LaMini-Flan-T5 model and fast inference pipeline."""

    def __init__(self):
        self.model_name = settings.MODEL_NAME
        self.max_input_tokens = settings.MAX_INPUT_TOKENS
        self.num_beams = settings.NUM_BEAMS
        self.no_repeat_ngram_size = settings.NO_REPEAT_NGRAM_SIZE

        if settings.DEVICE:
            self.device = settings.DEVICE.lower()
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSeq2SeqLM] = None
        self.cache = LRUCache(capacity=settings.CACHE_MAX_SIZE)
        self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Check if model and tokenizer are loaded in memory."""
        return self._is_loaded

    def _configure_cpu_threads(self) -> None:
        """Tune PyTorch CPU thread count to physical cores to prevent SMT contention."""
        if self.device != "cpu":
            return
        if settings.CPU_THREADS > 0:
            target_threads = settings.CPU_THREADS
        else:
            logical = os.cpu_count() or 4
            target_threads = min(6, max(1, logical // 2))
        torch.set_num_threads(target_threads)
        logger.info("Configured PyTorch CPU threads: %d (logical cores: %s)", target_threads, os.cpu_count())

    def load_model(self) -> None:
        """Load tokenizer and weights into device memory once at application startup."""
        if self._is_loaded:
            logger.info("Model '%s' is already loaded.", self.model_name)
            return

        logger.info("Loading model '%s' on device '%s'...", self.model_name, self.device)
        start_time = time.time()
        self._configure_cpu_threads()

        # Prefer local HF cache first for instant startup without hub roundtrip
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, local_files_only=True)
        except Exception:
            logger.info("Model '%s' not in local cache, downloading from Hugging Face...", self.model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

        self.model.to(self.device)
        self.model.eval()
        self._is_loaded = True

        # Warm up allocator & kernel paths with a tiny pass
        try:
            warm_inp = self.tokenizer("Summarize: Hello world.", return_tensors="pt").to(self.device)
            with torch.inference_mode():
                self.model.generate(
                    warm_inp["input_ids"],
                    attention_mask=warm_inp.get("attention_mask"),
                    num_beams=1,
                    max_new_tokens=8,
                )
        except Exception as exc:
            logger.debug("Warmup skipped: %s", exc)

        elapsed = time.time() - start_time
        logger.info("Model '%s' ready on %s in %.2f seconds.", self.model_name, self.device, elapsed)

    def generate_text(
        self,
        prompt: str,
        min_length: int = 20,
        max_new_tokens: int = 120,
        max_input_tokens: Optional[int] = None,
    ) -> str:
        """Run fast instruction-prompted inference on LaMini-Flan-T5 under torch.inference_mode()."""
        if not self._is_loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Summarizer model is not loaded.")

        token_limit = max_input_tokens or self.max_input_tokens
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=token_limit,
            truncation=True,
        ).to(self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                num_beams=self.num_beams,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
                repetition_penalty=1.15,
                min_length=min_length,
                max_new_tokens=max_new_tokens,
                early_stopping=self.num_beams > 1,
                length_penalty=1.0,
            )

        decoded = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return trim_incomplete_sentence(decoded)

    def _generate_single_chunk_summary(
        self,
        text: str,
        min_length: int,
        max_new_tokens: int,
    ) -> str:
        """Run fast inference on a single text context under torch.inference_mode()."""
        prompt = f"Summarize the following text:\n{text.strip()}"
        return self.generate_text(
            prompt=prompt,
            min_length=min_length,
            max_new_tokens=max_new_tokens,
        )

    def summarize_transcript(
        self,
        cleaned_transcript: str,
        length_option: SummaryLength = SummaryLength.MEDIUM,
    ) -> Tuple[str, int]:
        """Execute fast (<10s) salience-distilled abstractive summarization.

        1. Chunk transcript to measure total transcript span (`total_chunks`).
        2. If 1 chunk, run LaMini-Flan-T5 directly.
        3. If multi-chunk, distill the full timeline into a high-salience context
           within token budget and synthesize in one fast neural pass.
        """
        if not cleaned_transcript.strip():
            return "", 0

        target_cfg = LENGTH_CONFIGS.get(length_option, LENGTH_CONFIGS[SummaryLength.MEDIUM])

        chunks = chunk_text(
            text=cleaned_transcript,
            tokenizer=self.tokenizer,
            max_input_tokens=self.max_input_tokens,
            target_words=settings.CHUNK_WORD_TARGET,
            overlap_words=settings.CHUNK_OVERLAP_WORDS,
            prompt_prefix="Summarize the following text:\n",
        )

        if not chunks:
            return "", 0

        total_chunks = len(chunks)

        focused_transcript = filter_boilerplate_sentences(cleaned_transcript)

        if total_chunks == 1:
            logger.info("Transcript fits in 1 chunk. Performing direct summarization.")
            context_text = focused_transcript
        else:
            logger.info(
                "Distilling %d-chunk transcript into high-salience context for fast single-pass inference...",
                total_chunks,
            )
            context_text = distill_long_transcript(
                text=focused_transcript,
                tokenizer=self.tokenizer,
                max_input_tokens=self.max_input_tokens,
                prompt_prefix="Summarize the following text:\n",
            )

        summary = self._generate_single_chunk_summary(
            text=context_text,
            min_length=target_cfg["min_length"],
            max_new_tokens=target_cfg["max_new_tokens"],
        )

        return summary, total_chunks


summarizer_service = SummarizerService()
