"""Unit tests for text preprocessing, chunking, and bullet point extraction."""

from unittest.mock import MagicMock
from app.services.preprocess import (
    clean_transcript,
    split_sentences,
    chunk_text,
    distill_long_transcript,
    extract_bullet_points,
    trim_incomplete_sentence,
)


class TestTranscriptCleaning:
    """Tests for clean_transcript."""

    def test_removes_sound_tags(self):
        raw = [
            {"text": "[Music] Hello everyone [Applause].", "start": 0.0, "duration": 2.0},
            {"text": "Today we discuss [Laughter] AI models.", "start": 2.0, "duration": 2.0},
        ]
        cleaned = clean_transcript(raw)
        assert "[Music]" not in cleaned
        assert "[Applause]" not in cleaned
        assert "[Laughter]" not in cleaned
        assert "Hello everyone." in cleaned
        assert "Today we discuss AI models." in cleaned

    def test_normalizes_whitespace(self):
        raw = [
            {"text": "Hello   world,\n\nthis   is \t a   test.", "start": 0.0, "duration": 1.0}
        ]
        cleaned = clean_transcript(raw)
        assert "  " not in cleaned
        assert "\n" not in cleaned
        assert "\t" not in cleaned

    def test_restores_basic_punctuation_on_unpunctuated_stream(self):
        # Simulating unpunctuated auto-caption stream
        raw = [
            {"text": "welcome back to another video today we are learning python it is simple", "start": 0.0, "duration": 4.0},
            {"text": "now we will see how functions work in python and why they matter", "start": 4.1, "duration": 4.0},
        ]
        cleaned = clean_transcript(raw)
        # Should contain at least one terminal punctuation mark and end with a period
        assert any(p in cleaned for p in [".", "!", "?"])
        assert cleaned.endswith(".")


class TestChunking:
    """Tests for token-aware chunking."""

    def test_single_chunk_when_within_limit(self):
        text = "This is a short transcript with only one clear sentence."
        chunks = chunk_text(text, tokenizer=None, max_input_tokens=512)
        assert len(chunks) == 1
        assert chunks[0] == text

    def test_chunking_with_mock_tokenizer(self):
        # Create a mock tokenizer where 1 token = 1 word
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.side_effect = lambda txt, **kw: [100] * len(txt.split())
        mock_tokenizer.decode.side_effect = lambda ids, **kw: " ".join(["word"] * len(ids))

        # Long text with multiple sentences
        sentence = "This is a meaningful sentence with several words that explains an important topic."
        long_text = " ".join([sentence for _ in range(60)])  # ~720 words

        chunks = chunk_text(
            text=long_text,
            tokenizer=mock_tokenizer,
            max_input_tokens=200,
            target_words=100,
            overlap_words=20,
        )

        assert len(chunks) > 1
        for chunk in chunks:
            assert len(chunk.split()) <= 200

    def test_sentence_boundary_respected(self):
        s1 = "First sentence about machine learning."
        s2 = "Second sentence discussing data processing."
        s3 = "Third sentence about deep neural networks."
        full_text = f"{s1} {s2} {s3}"

        sentences = split_sentences(full_text)
        assert len(sentences) == 3
        assert sentences[0] == s1
        assert sentences[1] == s2
        assert sentences[2] == s3


class TestBulletPointsExtraction:
    """Tests for extract_bullet_points."""

    def test_exact_range_extraction(self):
        summary = (
            "Sentence one explains the foundation of machine learning models. "
            "Sentence two discusses how data is prepared for training algorithms. "
            "Sentence three highlights the advantages of attention mechanisms. "
            "Sentence four evaluates the performance across benchmark datasets. "
            "Sentence five concludes with practical suggestions for implementation."
        )
        bullets = extract_bullet_points(summary, min_bullets=4, max_bullets=6)
        assert len(bullets) == 5
        for b in bullets:
            assert b.endswith(".")
            assert b[0].isupper()

    def test_truncation_to_max_bullets(self):
        sentences = [
            f"Sentence number {i} provides meaningful insights into transformer architectures and AI systems."
            for i in range(1, 10)
        ]
        summary = " ".join(sentences)
        bullets = extract_bullet_points(summary, min_bullets=4, max_bullets=6)
        assert 4 <= len(bullets) <= 6

    def test_handles_short_summary(self):
        summary = "This is a single short sentence."
        bullets = extract_bullet_points(summary, min_bullets=4, max_bullets=6)
        assert len(bullets) >= 1
        assert bullets[0].startswith("This is a single short sentence.")


class TestFastDistillationAndTrimming:
    """Tests for fast (<10s) long-transcript distillation and sentence trimming."""

    def test_distill_long_transcript_respects_budget_and_order(self):
        sentences = [
            f"Section {i} explains key transformer optimization concept number {i} in detail."
            for i in range(1, 61)
        ]
        long_text = " ".join(sentences)
        distilled = distill_long_transcript(long_text, tokenizer=None, max_input_tokens=200)
        assert len(distilled.split()) < len(long_text.split())
        assert "Section 1 " in distilled
        assert len(distilled) > 0

    def test_trim_incomplete_sentence_removes_trailing_fragment(self):
        raw = "Transformers process tokens in parallel. Attention weights capture context across"
        assert trim_incomplete_sentence(raw) == "Transformers process tokens in parallel."

    def test_trim_incomplete_sentence_keeps_complete_text(self):
        raw = "Transformers process tokens in parallel."
        assert trim_incomplete_sentence(raw) == raw


def test_distill_long_transcript_stays_within_budget():
    """Ensure multi-chunk transcripts condense cleanly within token budget."""
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode.side_effect = lambda txt, **kw: [1] * len(txt.split())
    sentences = [
        f"Section {i} explains key deep learning concepts, gradients, and transformer scaling laws in detail."
        for i in range(1, 120)
    ]
    long_text = " ".join(sentences)
    distilled = distill_long_transcript(long_text, tokenizer=mock_tokenizer, max_input_tokens=300)
    assert len(distilled.split()) <= 300
    assert "Section 1 " in distilled
