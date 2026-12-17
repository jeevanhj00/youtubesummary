"""Text preprocessing, cleaning, token-aware chunking, and bullet point extraction."""

import html
import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Common English stopwords for informativeness ranking
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on",
    "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some",
    "such", "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then",
    "there", "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we",
    "we'd", "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's",
    "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with",
    "won't", "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}


def clean_transcript(transcript_segments: List[Dict[str, Any]]) -> str:
    """Join and clean transcript segments.

    Pipeline operations:
    1. Join segment texts with pause-aware boundary detection.
    2. Decode HTML entities (e.g. &amp;, &quot;).
    3. Remove sound tags: [Music], [Applause], [Laughter], [Cheering], etc.
    4. Normalize whitespace (tabs, newlines, multiple spaces).
    5. Add basic punctuation and sentence capitalization if missing in auto-captions.

    Args:
        transcript_segments: List of dicts containing 'text', 'start', and optionally 'duration'.

    Returns:
        Cleaned, normalized text string with basic punctuation.
    """
    if not transcript_segments:
        return ""

    joined_pieces: List[str] = []
    prev_end: float = 0.0

    for idx, segment in enumerate(transcript_segments):
        if isinstance(segment, dict):
            raw_snippet = segment.get("text", "")
            start = float(segment.get("start", 0.0))
            duration = float(segment.get("duration", 0.0))
        else:
            raw_snippet = getattr(segment, "text", "")
            start = float(getattr(segment, "start", 0.0))
            duration = float(getattr(segment, "duration", 0.0))

        if not raw_snippet:
            continue

        end = start + duration

        snippet = html.unescape(raw_snippet).strip()

        # Insert a period if there was a noticeable pause (> 1.2s) between segments
        # and the previous piece did not end with punctuation
        if idx > 0 and (start - prev_end) > 1.2 and joined_pieces:
            last = joined_pieces[-1]
            if last and last[-1] not in ".!?":
                joined_pieces[-1] = last + "."

        joined_pieces.append(snippet)
        prev_end = end

    text = " ".join(joined_pieces)

    # Remove [Music], [Applause], [Laughter], etc. (bracketed and parenthesized tags)
    text = re.sub(
        r"\[(?i:music|applause|laughter|snicker|cheering|gasp|sigh|groan|chuckle|silence|background noise|music playing|sound effect)\]",
        "",
        text,
    )
    text = re.sub(r"\[[A-Za-z\s]+\]", "", text)
    text = re.sub(r"\((?i:music|applause|laughter|cheering)\)", "", text)

    # Normalize repeated whitespace and remove stray spaces before punctuation
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    # Add punctuation if auto-captions have none
    text = _restore_basic_punctuation(text)

    return text


def _restore_basic_punctuation(text: str) -> str:
    """Detect unpunctuated auto-captions and restore basic sentence boundaries."""
    if not text:
        return ""

    words = text.split()
    if not words:
        return ""

    # Count existing terminal punctuation marks
    punct_count = sum(text.count(p) for p in [".", "!", "?"])
    is_mostly_unpunctuated = punct_count < max(1, len(words) // 35)

    if is_mostly_unpunctuated:
        # Punctuate at common discourse transition markers after a reasonable word span
        transition_words = {
            "so", "now", "today", "then", "however", "therefore", "first", "second",
            "finally", "next", "also", "additionally", "meanwhile", "furthermore",
            "in fact", "in this video", "welcome back"
        }

        reconstructed: List[str] = []
        clause_len = 0

        for i, word in enumerate(words):
            reconstructed.append(word)
            clause_len += 1

            lower_word = word.lower().rstrip(".,!?")
            next_word = words[i + 1].lower() if i + 1 < len(words) else ""

            # Check if we should insert a period
            should_terminate = (
                (clause_len >= 14 and (next_word in transition_words or lower_word in {"video", "today", "channel"}))
                or clause_len >= 28
            )

            if should_terminate and not word.endswith((".", "!", "?")):
                reconstructed[-1] = word + "."
                clause_len = 0

        text = " ".join(reconstructed)

    # Ensure sentences start with capital letters
    sentences = re.split(r"(?<=[.!?])\s+", text)
    capitalized = [s[:1].upper() + s[1:] if s else "" for s in sentences if s]
    text = " ".join(capitalized)

    # Ensure trailing sentence punctuation
    if text and text[-1] not in ".!?":
        text += "."

    return text


def split_sentences(text: str) -> List[str]:
    """Split text into sentences while respecting common abbreviations."""
    if not text:
        return []

    # Regex splits on terminal punctuation followed by space and capital letter or quote
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])", text)
    cleaned = [s.strip() for s in raw_sentences if s.strip()]

    # If regex did not split (e.g. non-standard casing), fall back to general punctuation split
    if len(cleaned) <= 1 and any(p in text for p in [".", "!", "?"]):
        fallback = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(fallback) > len(cleaned):
            cleaned = fallback

    return cleaned


def chunk_text(
    text: str,
    tokenizer: Any = None,
    max_input_tokens: int = 512,
    target_words: int = 400,
    overlap_words: int = 50,
    prompt_prefix: str = "Summarize the following text:\n",
) -> List[str]:
    """Split cleaned text into sentence-bounded chunks verified against model token limits.

    Ensures that (prompt_prefix + chunk) never exceeds max_input_tokens (512 tokens for T5).

    Args:
        text: The cleaned transcript text.
        tokenizer: Hugging Face PreTrainedTokenizer instance (or None for fallback).
        max_input_tokens: Maximum token length allowed by the model (default 512).
        target_words: Target word count per chunk (default ~400).
        overlap_words: Overlapping word count between consecutive chunks (default ~50).
        prompt_prefix: Prefix prepended to chunks during summarization.

    Returns:
        List of text chunks guaranteed to stay within tokenizer limits.
    """
    if not text.strip():
        return []

    sentences = split_sentences(text)
    if not sentences:
        sentences = [text]

    # Calculate token budget for chunk content
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        prompt_tokens = len(tokenizer.encode(prompt_prefix, add_special_tokens=False))
        # Reserve 10 safety tokens for special tokens (e.g. </s>, padding)
        token_budget = max(50, max_input_tokens - prompt_tokens - 10)
    else:
        # Fallback approximation: 1 token ~ 0.75 words, so 512 tokens ~ 384 words
        token_budget = int(max_input_tokens * 0.8)

    def count_tokens(snippet: str) -> int:
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            return len(tokenizer.encode(snippet, add_special_tokens=False))
        return int(len(snippet.split()) * 1.3)

    # Check if entire text fits in a single chunk (avoid encoding huge texts past model_max_length)
    if len(text.split()) <= token_budget and count_tokens(text) <= token_budget:
        return [text]

    chunks: List[str] = []
    current_sentences: List[str] = []
    current_words = 0

    i = 0
    while i < len(sentences):
        sent = sentences[i]
        sent_words = len(sent.split())

        # Test chunk with candidate sentence added
        candidate_sentences = current_sentences + [sent]
        candidate_text = " ".join(candidate_sentences)
        candidate_tokens = count_tokens(candidate_text)

        # Check if adding this sentence violates token limit or exceeds target word count
        if candidate_tokens <= token_budget and (current_words + sent_words <= target_words + 50):
            current_sentences.append(sent)
            current_words += sent_words
            i += 1
        elif current_sentences:
            # Finalize current chunk
            chunk_str = " ".join(current_sentences)
            chunks.append(chunk_str)

            # Build overlap from the end of current chunk
            overlap_sentences: List[str] = []
            overlap_word_acc = 0
            for prev_sent in reversed(current_sentences):
                p_words = len(prev_sent.split())
                if overlap_word_acc + p_words <= overlap_words:
                    overlap_sentences.insert(0, prev_sent)
                    overlap_word_acc += p_words
                else:
                    break

            current_sentences = overlap_sentences
            current_words = overlap_word_acc
            # Note: we do not increment i here so the current sentence is evaluated for the next chunk
        else:
            # Single sentence is larger than token budget: slice sentence on tokens
            if tokenizer is not None and hasattr(tokenizer, "encode"):
                sent_tokens = tokenizer.encode(sent, add_special_tokens=False)
                step = token_budget
                for start_idx in range(0, len(sent_tokens), step):
                    sub_slice = sent_tokens[start_idx : start_idx + step]
                    chunks.append(tokenizer.decode(sub_slice, skip_special_tokens=True).strip())
            else:
                words_list = sent.split()
                step = int(token_budget * 0.7)
                for start_idx in range(0, len(words_list), step):
                    chunks.append(" ".join(words_list[start_idx : start_idx + step]))
            i += 1

    if current_sentences:
        final_str = " ".join(current_sentences)
        # Avoid duplicate trailing chunk if identical to last
        if not chunks or chunks[-1] != final_str:
            chunks.append(final_str)

    logger.info("Split transcript into %d chunks (token budget: %d)", len(chunks), token_budget)
    return chunks


def trim_incomplete_sentence(text: str) -> str:
    """Trim trailing incomplete clause when generation stops at max_new_tokens."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    if cleaned[-1] in ".!?":
        return cleaned

    last_punct = max(cleaned.rfind("."), cleaned.rfind("!"), cleaned.rfind("?"))
    if last_punct >= max(20, len(cleaned) // 3):
        return cleaned[: last_punct + 1].strip()
    return cleaned + "."


_BOILERPLATE_SENTENCE_RE = re.compile(
    r"^(?:welcome to|today we are talking|good morning|hello|hi everyone)|"
    r"\b(welcome back|subscribe|thumbs up|like and subscribe|check the links|"
    r"remember to check|playback speed|let me know in the comments|"
    r"grab a coffee|see you in the next|office hours|adjust the projector|"
    r"microphones are working|short break|practice sheet|thank you for watching|"
    r"thanks for watching|thanks for tuning in|bring your scientific calculators|"
    r"submitted before friday|good morning class|glad to see you again|"
    r"this channel brings you|register yourself|press the bell icon|"
    r"join channel membership|whatsapp channel|telegram channel|"
    r"want a more organised|want a more organized|best \d+ hashtags)\b",
    re.IGNORECASE,
)


def filter_boilerplate_sentences(text: str) -> str:
    """Remove pure channel-greeting/housekeeping sentences so T5 focuses on core content."""
    sentences = split_sentences(text)
    if len(sentences) <= 3:
        return text
    substantive = [s for s in sentences if not _BOILERPLATE_SENTENCE_RE.search(s)]
    if len(substantive) >= 3:
        return " ".join(substantive)
    return text


def distill_long_transcript(
    text: str,
    tokenizer: Any = None,
    max_input_tokens: int = 420,
    prompt_prefix: str = "Summarize the following text:\n",
) -> str:
    """Condense a multi-chunk transcript into a chronological high-salience context (< 15ms).

    Partitions sentences across the entire video timeline into equal buckets and picks the
    highest-information sentences round-robin from start, middle, and end so the LLM receives
    balanced coverage within a single fast forward pass.
    """
    if not text.strip():
        return ""

    sentences = split_sentences(text)
    if len(sentences) <= 3:
        return text

    if tokenizer is not None and hasattr(tokenizer, "encode"):
        prompt_tokens = len(tokenizer.encode(prompt_prefix, add_special_tokens=False))
        token_budget = max(80, max_input_tokens - prompt_tokens - 16)
        count_tokens = lambda s: len(tokenizer.encode(s, add_special_tokens=False))
    else:
        token_budget = int(max_input_tokens * 0.78)
        count_tokens = lambda s: int(len(s.split()) * 1.3)

    if len(text.split()) <= token_budget and count_tokens(text) <= token_budget:
        return text

    # Compute content word frequencies across entire transcript
    word_freq: Dict[str, int] = {}
    for sent in sentences:
        for w in re.findall(r"\b[a-zA-Z]{3,}\b", sent.lower()):
            if w not in STOPWORDS:
                word_freq[w] = word_freq.get(w, 0) + 1

    # Score every sentence with TF-IDF-like density + sweet-spot length + positional weight
    scored: List[tuple] = []
    total_sents = len(sentences)
    for idx, sent in enumerate(sentences):
        words = sent.split()
        wcount = len(words)
        if wcount < 5:
            score = 0.1
        else:
            salience = sum(
                word_freq.get(w.lower().strip(".,!?\"'"), 0)
                for w in words
                if w.lower() not in STOPWORDS
            ) / max(1, wcount ** 0.65)
            length_bonus = 1.25 if 9 <= wcount <= 32 else 0.75
            edge_bonus = 1.25 if (idx < 2 or idx >= total_sents - 2) else 1.0
            score = salience * length_bonus * edge_bonus
        tok_len = count_tokens(sent)
        scored.append((idx, score, tok_len, sent))

    # Stratify into timeline buckets so beginning, middle, and conclusion are evenly represented
    num_buckets = min(8, max(3, total_sents // 4))
    bucket_size = max(1, (total_sents + num_buckets - 1) // num_buckets)
    buckets: List[List[tuple]] = []
    for start in range(0, total_sents, bucket_size):
        bucket = sorted(scored[start : start + bucket_size], key=lambda x: x[1], reverse=True)
        if bucket:
            buckets.append(bucket)

    selected_indices: set = set()
    used_tokens = 0
    made_progress = True

    while made_progress and used_tokens < token_budget:
        made_progress = False
        for bucket in buckets:
            while bucket and bucket[0][0] in selected_indices:
                bucket.pop(0)
            if not bucket:
                continue
            idx, _, tok_len, _ = bucket[0]
            if used_tokens + tok_len + 1 <= token_budget:
                bucket.pop(0)
                selected_indices.add(idx)
                used_tokens += tok_len + 1
                made_progress = True

    if not selected_indices:
        # Fallback: take leading tokens
        return " ".join(sentences[:3])

    ordered = [sentences[i] for i in sorted(selected_indices)]
    distilled = " ".join(ordered)
    logger.info(
        "Distilled %d sentences into %d representative sentences (%d/%d tokens).",
        total_sents,
        len(ordered),
        used_tokens,
        token_budget,
    )
    return distilled


def extract_bullet_points(
    summary: str,
    min_bullets: int = 4,
    max_bullets: int = 6,
) -> List[str]:
    """Split summary into sentences and extract the 4 to 6 most informative bullet points.

    Informative scoring criteria:
    - Sentence length (favors substantive sentences between 8 and 35 words).
    - Content word density (frequency of non-stopword tokens).
    - Preserves logical chronological sequence of the selected points.

    Args:
        summary: The generated abstractive summary text.
        min_bullets: Minimum number of bullet points to return (default 4).
        max_bullets: Maximum number of bullet points to return (default 6).

    Returns:
        List of 4 to 6 clean bullet point strings.
    """
    if not summary.strip():
        return []

    sentences = split_sentences(summary)

    # Clean leading hyphens, bullets, numbering
    cleaned_sentences: List[str] = []
    for s in sentences:
        s = re.sub(r"^[\s*\-•\d.]+", "", s).strip()
        if len(s.split()) >= 4:
            if s[-1] not in ".!?":
                s += "."
            cleaned_sentences.append(s[:1].upper() + s[1:])

    total_sentences = len(cleaned_sentences)

    # If within desired range, return all sentences directly
    if min_bullets <= total_sentences <= max_bullets:
        return cleaned_sentences

    # If fewer than min_bullets, attempt clause breakdown or return available
    if total_sentences < min_bullets:
        expanded: List[str] = []
        for s in cleaned_sentences:
            clauses = re.split(r";|\s+(?:and also|furthermore|additionally)\s+", s)
            for c in clauses:
                c = c.strip()
                if len(c.split()) >= 5:
                    if c[-1] not in ".!?":
                        c += "."
                    expanded.append(c[:1].upper() + c[1:])
                if len(expanded) >= max_bullets:
                    break
        if len(expanded) >= min_bullets:
            return expanded[:max_bullets]
        return cleaned_sentences if cleaned_sentences else [summary]

    # If more than max_bullets: rank by informativeness
    # Calculate word frequency among content words
    word_freq: Dict[str, int] = {}
    for s in cleaned_sentences:
        for w in re.findall(r"\b[a-zA-Z]{3,}\b", s.lower()):
            if w not in STOPWORDS:
                word_freq[w] = word_freq.get(w, 0) + 1

    scored_sentences = []
    for idx, s in enumerate(cleaned_sentences):
        words = s.split()
        word_count = len(words)

        # Content density score
        content_score = sum(
            word_freq.get(w.lower().strip(".,!?\"'"), 0)
            for w in words
            if w.lower() not in STOPWORDS
        ) / max(1, word_count)

        # Length score (penalize extreme short or long)
        if 8 <= word_count <= 32:
            length_multiplier = 1.2
        else:
            length_multiplier = 0.8

        # Position boost for first sentence (contextual setup)
        pos_boost = 1.3 if idx == 0 else 1.0

        total_score = content_score * length_multiplier * pos_boost
        scored_sentences.append((idx, total_score, s))

    # Pick top N sentences by score, then re-sort by original appearance index
    target_count = min(max_bullets, max(min_bullets, total_sentences))
    top_picks = sorted(scored_sentences, key=lambda x: x[1], reverse=True)[:target_count]
    top_picks_chronological = sorted(top_picks, key=lambda x: x[0])

    return [s for _, _, s in top_picks_chronological]
