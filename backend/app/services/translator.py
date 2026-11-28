"""Fast multi-language translation service supporting Indic, Asian, and European languages."""

import logging
import re
from typing import Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES: List[Dict[str, str]] = [
    {"code": "en", "name": "English", "native_name": "English"},
    {"code": "kn", "name": "Kannada", "native_name": "ಕನ್ನಡ"},
    {"code": "hi", "name": "Hindi", "native_name": "हिन्दी"},
    {"code": "ta", "name": "Tamil", "native_name": "தமிழ்"},
    {"code": "te", "name": "Telugu", "native_name": "తెలుగు"},
    {"code": "ml", "name": "Malayalam", "native_name": "മലയാളം"},
    {"code": "ja", "name": "Japanese", "native_name": "日本語"},
    {"code": "ru", "name": "Russian", "native_name": "Русский"},
    {"code": "fr", "name": "French", "native_name": "Français"},
    {"code": "de", "name": "German", "native_name": "Deutsch"},
]

LANGUAGE_MAP: Dict[str, Dict[str, str]] = {item["code"]: item for item in SUPPORTED_LANGUAGES}

# Friendly aliases & common spelling variations mapped to canonical ISO 639-1 codes
LANGUAGE_ALIASES: Dict[str, str] = {
    "english": "en",
    "eng": "en",
    "kannada": "kn",
    "kan": "kn",
    "hindi": "hi",
    "hin": "hi",
    "tamil": "ta",
    "tam": "ta",
    "telugu": "te",
    "telgu": "te",
    "tel": "te",
    "malayalam": "ml",
    "malyalum": "ml",
    "mal": "ml",
    "japanese": "ja",
    "japanees": "ja",
    "jp": "ja",
    "jpn": "ja",
    "russian": "ru",
    "rus": "ru",
    "french": "fr",
    "fra": "fr",
    "german": "de",
    "germman": "de",
    "deu": "de",
}

_TRANSLATE_URL = "https://translate.googleapis.com/translate_a/single"
_CHUNK_CHAR_LIMIT = 3500
_BATCH_SEP = "\n[[[SEP]]]\n"

# Shared pooled HTTP client for low-latency keep-alive requests
_http_client = httpx.Client(
    timeout=httpx.Timeout(6.0, connect=3.0),
    headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
)


def is_auto_language(language: Optional[str]) -> bool:
    """Return True if caller requested automatic language detection."""
    if not language or not isinstance(language, str):
        return True
    return language.strip().lower() in {"", "auto", "detect"}


def detect_text_language(text: str) -> str:
    """Detect language code from text using instant Unicode script checks + Google detect fallback."""
    if not text or not text.strip():
        return "en"

    # Instant script detection for non-Latin supported languages
    script_ranges = [
        ("kn", r"[\u0C80-\u0CFF]"),  # Kannada
        ("hi", r"[\u0900-\u097F]"),  # Hindi / Devanagari
        ("ta", r"[\u0B80-\u0BFF]"),  # Tamil
        ("te", r"[\u0C00-\u0C7F]"),  # Telugu
        ("ml", r"[\u0D00-\u0D7F]"),  # Malayalam
        ("ja", r"[\u3040-\u30FF\u4E00-\u9FFF]"),  # Japanese Kana / Kanji
        ("ru", r"[\u0400-\u04FF]"),  # Russian / Cyrillic
    ]
    best_code = None
    best_count = 0
    for code, pattern in script_ranges:
        count = len(re.findall(pattern, text))
        if count > best_count:
            best_count = count
            best_code = code

    if best_code and best_count >= 2:
        return best_code

    # For Latin-script titles/text (en, fr, de, etc.), query Google Translate auto-detect
    snippet = text.strip()[:300]
    try:
        resp = _http_client.get(
            _TRANSLATE_URL,
            params={"client": "gtx", "sl": "auto", "tl": "en", "dt": "t", "q": snippet},
        )
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list) and len(payload) > 2 and isinstance(payload[2], str):
            detected = normalize_language_code(payload[2])
            return detected
    except Exception as exc:
        logger.debug("Language auto-detection fallback failed: %s", exc)

    return "en"


def normalize_language_code(language: str) -> str:
    """Normalize ISO code or language name to a canonical supported code (defaults to 'en')."""
    if not language or not isinstance(language, str):
        return "en"
    cleaned = language.strip().lower()
    if cleaned in LANGUAGE_MAP:
        return cleaned
    if cleaned in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[cleaned]
    short = cleaned.split("-")[0].split("_")[0]
    if short in LANGUAGE_MAP:
        return short
    return "en"


def get_language_display_name(code: str) -> str:
    """Return human-readable English + native name for a language code."""
    entry = LANGUAGE_MAP.get(code)
    if not entry:
        return "English"
    if entry["code"] == "en":
        return "English"
    return f"{entry['name']} ({entry['native_name']})"


def _translate_chunk(text: str, target_lang: str, source_lang: str = "auto") -> str:
    """Translate a single text chunk (<= 3500 chars) via Google Translate endpoint."""
    if not text.strip() or target_lang == source_lang:
        return text

    params = {
        "client": "gtx",
        "sl": source_lang,
        "tl": target_lang,
        "dt": "t",
        "q": text,
    }
    resp = _http_client.get(_TRANSLATE_URL, params=params)
    resp.raise_for_status()
    payload = resp.json()
    if not payload or not isinstance(payload, list) or not payload[0]:
        return text
    return "".join(seg[0] for seg in payload[0] if seg and seg[0]).strip()


def translate_text(text: str, target_lang: str, source_lang: str = "auto") -> str:
    """Translate arbitrary-length text into target_lang, splitting safely on sentence boundaries."""
    if not text or not text.strip():
        return text

    target_code = normalize_language_code(target_lang)
    if target_code == source_lang:
        return text

    if len(text) <= _CHUNK_CHAR_LIMIT:
        try:
            return _translate_chunk(text, target_code, source_lang)
        except Exception as exc:
            logger.warning("Translation failed for target '%s': %s", target_code, exc)
            return text

    # Split cleanly into chunks <= _CHUNK_CHAR_LIMIT
    parts: List[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?।。])\s+", text):
        if len(current) + len(sentence) + 1 <= _CHUNK_CHAR_LIMIT:
            current = f"{current} {sentence}".strip() if current else sentence
        else:
            if current:
                parts.append(current)
            current = sentence[:_CHUNK_CHAR_LIMIT]
    if current:
        parts.append(current)

    translated_parts: List[str] = []
    for part in parts:
        try:
            translated_parts.append(_translate_chunk(part, target_code, source_lang))
        except Exception as exc:
            logger.warning("Chunk translation failed for target '%s': %s", target_code, exc)
            translated_parts.append(part)

    return " ".join(translated_parts).strip()


def translate_summary_and_bullets(
    summary: str,
    bullet_points: List[str],
    target_lang: str,
    source_lang: str = "en",
) -> Tuple[str, List[str]]:
    """Translate both summary and bullet points in a single fast request when possible."""
    target_code = normalize_language_code(target_lang)
    if target_code == source_lang:
        return summary, bullet_points

    items = [summary] + list(bullet_points)
    combined = _BATCH_SEP.join(items)

    if len(combined) <= _CHUNK_CHAR_LIMIT:
        try:
            translated_combined = _translate_chunk(combined, target_code, source_lang)
            # Match separator even if translator added spaces around brackets
            split_items = re.split(r"\s*\[\[\[\s*SEP\s*\]\]\]\s*", translated_combined)
            if len(split_items) == len(items):
                cleaned_items = [item.strip() for item in split_items]
                return cleaned_items[0], cleaned_items[1:]
        except Exception as exc:
            logger.warning("Batch translation error for '%s', falling back: %s", target_code, exc)

    # Fallback: translate summary and joined bullets separately
    translated_summary = translate_text(summary, target_code, source_lang)
    if not bullet_points:
        return translated_summary, []

    joined_bullets = "\n".join(bullet_points)
    translated_bullets_block = translate_text(joined_bullets, target_code, source_lang)
    split_bullets = [line.strip() for line in translated_bullets_block.splitlines() if line.strip()]
    if len(split_bullets) == len(bullet_points):
        return translated_summary, split_bullets

    return translated_summary, [translate_text(b, target_code, source_lang) for b in bullet_points]
