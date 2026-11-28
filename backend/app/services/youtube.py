"""YouTube service for URL parsing, metadata extraction, and transcript fetching."""

import json
import logging
import re
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional
import requests
from fastapi import HTTPException
from youtube_transcript_api import YouTubeTranscriptApi


class _TimeoutSession(requests.Session):
    """Requests Session enforcing a strict per-request timeout so YouTube never hangs."""

    def __init__(self, timeout: float = 2.5):
        super().__init__()
        self._timeout = timeout

    def request(self, *args, **kwargs):  # type: ignore[override]
        kwargs.setdefault("timeout", self._timeout)
        return super().request(*args, **kwargs)

# Safely import exceptions across various versions of youtube-transcript-api
try:
    from youtube_transcript_api import TranscriptsDisabled
except ImportError:
    try:
        from youtube_transcript_api._errors import TranscriptsDisabled
    except ImportError:
        class TranscriptsDisabled(Exception): pass

try:
    from youtube_transcript_api import NoTranscriptFound
except ImportError:
    try:
        from youtube_transcript_api._errors import NoTranscriptFound
    except ImportError:
        class NoTranscriptFound(Exception): pass

try:
    from youtube_transcript_api import VideoUnavailable
except ImportError:
    try:
        from youtube_transcript_api._errors import VideoUnavailable
    except ImportError:
        class VideoUnavailable(Exception): pass

try:
    from youtube_transcript_api._errors import TooManyRequests
except ImportError:
    try:
        from youtube_transcript_api import TooManyRequests
    except ImportError:
        class TooManyRequests(Exception): pass

try:
    from youtube_transcript_api._errors import YouTubeRequestFailed
except ImportError:
    try:
        from youtube_transcript_api import YouTubeRequestFailed
    except ImportError:
        class YouTubeRequestFailed(Exception): pass

logger = logging.getLogger(__name__)

# Standard 11-character YouTube video ID pattern
YOUTUBE_ID_REGEX = re.compile(r"^[a-zA-Z0-9_-]{11}$")

# Fallback regex for extracting video IDs from mixed URLs
FALLBACK_URL_REGEX = re.compile(
    r"(?:v=|\/embed\/|\/shorts\/|\/v\/|\/live\/|youtu\.be\/)([a-zA-Z0-9_-]{11})"
)


def extract_video_id(url: str) -> str:
    """Extract YouTube video ID from various URL formats.

    Supports:
        - https://www.youtube.com/watch?v=VIDEO_ID
        - https://m.youtube.com/watch?v=VIDEO_ID
        - https://youtu.be/VIDEO_ID
        - https://www.youtube.com/embed/VIDEO_ID
        - https://www.youtube.com/shorts/VIDEO_ID
        - URLs with query params (e.g. &t=10s, ?si=..., ?feature=share)
        - Standalone 11-character video IDs

    Args:
        url: The input string or URL.

    Returns:
        The extracted 11-character video ID.

    Raises:
        HTTPException: Status code 400 if the URL is invalid or ID cannot be extracted.
    """
    if not url or not isinstance(url, str):
        raise HTTPException(
            status_code=400,
            detail="Invalid YouTube URL: URL must be a non-empty string."
        )

    clean_url = url.strip()

    # Direct 11-character video ID
    if YOUTUBE_ID_REGEX.match(clean_url):
        return clean_url

    parsed = urllib.parse.urlparse(clean_url)
    hostname = (parsed.hostname or "").lower()

    # 1. Check query parameters (watch?v=...)
    query_params = urllib.parse.parse_qs(parsed.query)
    if "v" in query_params and query_params["v"]:
        candidate = query_params["v"][0]
        if YOUTUBE_ID_REGEX.match(candidate):
            return candidate

    # 2. Check youtu.be shortlinks
    path_segments = [seg for seg in parsed.path.split("/") if seg]
    if hostname in {"youtu.be", "www.youtu.be"} and path_segments:
        candidate = path_segments[0]
        if YOUTUBE_ID_REGEX.match(candidate):
            return candidate

    # 3. Check paths like /embed/ID, /shorts/ID, /v/ID, /live/ID
    for prefix in ["embed", "shorts", "v", "live"]:
        if prefix in path_segments:
            idx = path_segments.index(prefix)
            if idx + 1 < len(path_segments):
                candidate = path_segments[idx + 1]
                if YOUTUBE_ID_REGEX.match(candidate):
                    return candidate

    # 4. Fallback regex matching
    match = FALLBACK_URL_REGEX.search(clean_url)
    if match:
        return match.group(1)

    logger.warning("Failed to extract video ID from input: %s", url)
    raise HTTPException(
        status_code=400,
        detail=f"Invalid YouTube URL format: unable to extract a valid 11-character video ID from '{url}'."
    )


def fetch_transcript(video_id: str, preferred_lang: str = "en") -> List[Dict[str, Any]]:
    """Fetch video transcript using youtube-transcript-api with priority fallbacks.

    Supports both v1.x (instance api.list) and legacy v0.x (class list_transcripts).

    Priority order:
        1. Manual captions in preferred language (or English variants)
        2. Auto-generated captions in preferred language (or English variants)
        3. Auto-translate any translatable caption track to English/preferred language

    Args:
        video_id: 11-character YouTube video ID.
        preferred_lang: Preferred language code (defaults to 'en').

    Returns:
        List of transcript snippet dicts: [{'text': str, 'start': float, 'duration': float}, ...]

    Raises:
        HTTPException:
            - 404 if video is unavailable or deleted
            - 422 if transcripts are disabled or no transcript could be found
            - 503 if YouTube rate limits or temporarily blocks the IP
    """
    logger.info("Fetching transcript for video ID: %s (preferred language: %s)", video_id, preferred_lang)

    try:
        # Check if version requires instance (v1.x) or class method (v0.x)
        if hasattr(YouTubeTranscriptApi, "list"):
            api_instance = YouTubeTranscriptApi(http_client=_TimeoutSession(timeout=2.5))
            transcript_list = api_instance.list(video_id)
        elif hasattr(YouTubeTranscriptApi, "list_transcripts"):
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        else:
            api_instance = YouTubeTranscriptApi(http_client=_TimeoutSession(timeout=2.5))
            transcript_list = api_instance.list(video_id)
    except VideoUnavailable as e:
        logger.error("Video unavailable for ID %s: %s", video_id, e)
        raise HTTPException(
            status_code=404,
            detail="The requested YouTube video is unavailable, private, or has been removed."
        ) from e
    except TranscriptsDisabled as e:
        logger.error("Transcripts disabled for ID %s: %s", video_id, e)
        raise HTTPException(
            status_code=422,
            detail="Subtitles/transcripts are disabled for this YouTube video."
        ) from e
    except TooManyRequests as e:
        logger.error("Rate limit/IP block while accessing transcripts for ID %s: %s", video_id, e)
        raise HTTPException(
            status_code=503,
            detail="YouTube rate limit reached or IP temporarily blocked by YouTube. Please try again later."
        ) from e
    except YouTubeRequestFailed as e:
        logger.error("YouTube request failed for ID %s: %s", video_id, e)
        raise HTTPException(
            status_code=503,
            detail=f"Communication with YouTube failed: {str(e)}"
        ) from e
    except Exception as e:
        err_msg = str(e).lower()
        if "ip" in err_msg and ("block" in err_msg or "ban" in err_msg):
            raise HTTPException(
                status_code=503,
                detail="YouTube has temporarily blocked requests from this IP address."
            ) from e
        logger.error("Unexpected error listing transcripts for ID %s: %s", video_id, e)
        raise HTTPException(
            status_code=422,
            detail=f"Could not retrieve transcripts for this video: {str(e)}"
        ) from e

    # Build language preferences (include common regional English codes if 'en')
    target_languages = [preferred_lang]
    if preferred_lang == "en":
        target_languages.extend(["en-US", "en-GB", "en-CA", "en-AU", "en-IN"])

    chosen_transcript = None

    # Step A: Prefer manual captions in target language
    try:
        chosen_transcript = transcript_list.find_manually_created_transcript(target_languages)
        logger.info("Found manually created transcript in %s", chosen_transcript.language_code)
    except NoTranscriptFound:
        logger.debug("No manually created transcript found for %s, trying auto-generated.", target_languages)

    # Step B: Prefer auto-generated captions in target language
    if chosen_transcript is None:
        try:
            chosen_transcript = transcript_list.find_generated_transcript(target_languages)
            logger.info("Found auto-generated transcript in %s", chosen_transcript.language_code)
        except NoTranscriptFound:
            logger.debug("No generated transcript found for %s, trying translation.", target_languages)

    # Step C: Auto-translate any available caption to target language
    if chosen_transcript is None:
        for t in transcript_list:
            if t.is_translatable:
                try:
                    chosen_transcript = t.translate(preferred_lang)
                    logger.info("Translating transcript from %s to %s", t.language_code, preferred_lang)
                    break
                except Exception as trans_err:
                    logger.warning("Failed translation from %s: %s", t.language_code, trans_err)
                    continue

    # Step D: General find_transcript fallback
    if chosen_transcript is None:
        try:
            chosen_transcript = transcript_list.find_transcript(target_languages)
        except NoTranscriptFound:
            pass

    # Step E: Fall back to any available transcript track if non-translatable
    if chosen_transcript is None:
        for t in transcript_list:
            chosen_transcript = t
            logger.info("Using available fallback transcript in %s", getattr(t, "language_code", "unknown"))
            break

    if chosen_transcript is None:
        raise HTTPException(
            status_code=422,
            detail=f"No suitable English or translatable transcript found for video '{video_id}'."
        )

    # Fetch raw segment data
    try:
        data = chosen_transcript.fetch()
        if not data:
            raise HTTPException(
                status_code=422,
                detail="The transcript retrieved for this video is empty."
            )
        # Support both v1.x FetchedTranscript (which has .to_raw_data()) and v0.x list of dicts
        if hasattr(data, "to_raw_data"):
            return data.to_raw_data()
        elif isinstance(data, list):
            return data
        return list(data)
    except TooManyRequests as e:
        raise HTTPException(
            status_code=503,
            detail="YouTube rate limit reached while downloading transcript segments."
        ) from e
    except Exception as e:
        logger.error("Failed to fetch transcript data: %s", e)
        raise HTTPException(
            status_code=422,
            detail=f"Failed to download transcript text: {str(e)}"
        ) from e


def fetch_video_metadata(video_id: str) -> Dict[str, Optional[str]]:
    """Fetch video title and thumbnail URL.

    Title is fetched via YouTube's public oEmbed service with a short timeout.
    Thumbnail URL uses the standard YouTube image CDN.

    Args:
        video_id: 11-character YouTube video ID.

    Returns:
        Dict with 'title' (str or None) and 'thumbnail' (str URL).
    """
    thumbnail = f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"
    title: Optional[str] = None

    oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={video_id}&format=json"
    try:
        req = urllib.request.Request(
            oembed_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        )
        with urllib.request.urlopen(req, timeout=1.8) as response:
            if response.status == 200:
                payload = json.loads(response.read().decode("utf-8"))
                title = payload.get("title")
    except Exception as e:
        logger.debug("Could not fetch oEmbed metadata for %s: %s", video_id, e)
        title = None

    return {
        "title": title,
        "thumbnail": thumbnail
    }


def detect_video_language(video_id: str, title: Optional[str] = None) -> Dict[str, Any]:
    """Automatically detect a YouTube video's primary language from its title and caption tracks.

    Never raises 422 if subtitles are disabled; falls back cleanly to title language detection.
    """
    from app.services.translator import detect_text_language, get_language_display_name, normalize_language_code

    # 1. Fast non-Latin script check from video title (0ms)
    if title:
        for pattern, code in [
            (r"[\u0C80-\u0CFF]", "kn"),
            (r"[\u0900-\u097F]", "hi"),
            (r"[\u0B80-\u0BFF]", "ta"),
            (r"[\u0C00-\u0C7F]", "te"),
            (r"[\u0D00-\u0D7F]", "ml"),
            (r"[\u3040-\u30FF\u4E00-\u9FFF]", "ja"),
            (r"[\u0400-\u04FF]", "ru"),
        ]:
            if len(re.findall(pattern, title)) >= 2:
                return {
                    "language": code,
                    "language_name": get_language_display_name(code),
                    "has_captions": None,
                }

    # 2. Check YouTube caption tracks (auto-generated ASR track reveals spoken language)
    has_captions: Optional[bool] = None
    try:
        if hasattr(YouTubeTranscriptApi, "list"):
            transcript_list = YouTubeTranscriptApi(http_client=_TimeoutSession(timeout=2.0)).list(video_id)
        else:
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)

        tracks = list(transcript_list)
        if tracks:
            has_captions = True
            # Auto-generated track reflects original spoken audio language
            generated_tracks = [t for t in tracks if getattr(t, "is_generated", False)]
            primary = generated_tracks[0] if generated_tracks else tracks[0]
            raw_code = getattr(primary, "language_code", "en") or "en"
            code = normalize_language_code(raw_code)
            return {
                "language": code,
                "language_name": get_language_display_name(code),
                "has_captions": True,
            }
        has_captions = False
    except TranscriptsDisabled:
        has_captions = False
    except Exception as exc:
        logger.debug("Caption track inspection skipped for %s: %s", video_id, exc)

    # 3. Fallback: detect language from title text (covers French/German/etc.)
    detected_code = detect_text_language(title) if title else "en"
    return {
        "language": detected_code,
        "language_name": get_language_display_name(detected_code),
        "has_captions": has_captions,
    }


_whisper_model_instance = None


def _get_whisper_model():
    """Lazy-load faster-whisper tiny INT8 model only when needed for captionless audio."""
    global _whisper_model_instance
    if _whisper_model_instance is None:
        from faster_whisper import WhisperModel
        _whisper_model_instance = WhisperModel("tiny", device="cpu", compute_type="int8", cpu_threads=6)
    return _whisper_model_instance


def _clean_video_description(raw_desc: str) -> str:
    """Strip URLs, hashtags, social links, and divider lines from a YouTube description."""
    if not raw_desc:
        return ""
    lines = []
    promo_prefixes = ("instagram", "facebook", "twitter", "x :", "telegram", "whatsapp", "email", "queries", "business", "follow", "subscribe", "join")
    for line in raw_desc.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if re.fullmatch(r"[-=_*•\s]{4,}", stripped):
            continue
        lower = stripped.lower()
        if lower.startswith(promo_prefixes) and (":" in stripped or "http" in lower):
            continue
        # Remove URLs, emails, hashtags
        cleaned = re.sub(r"https?://\S+", "", stripped)
        cleaned = re.sub(r"\S+@\S+\.\S+", "", cleaned)
        cleaned = re.sub(r"#\w+", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned.split()) >= 4:
            lines.append(cleaned)
    return " ".join(lines).strip()


def fetch_captionless_fallback(video_id: str) -> List[Dict[str, Any]]:
    """Fallback transcript extractor when YouTube subtitles are disabled.

    Tier 1 (~1s): Extracts and cleans the video's full YouTube description + title.
    Tier 2: If description has < 30 meaningful words, streams up to 60s of audio via
            yt-dlp + PyAV and runs faster-whisper speech-to-text/translation.
    """
    import httpx

    title = ""
    raw_desc = ""
    duration_sec = 60.0

    # Tier 1: Fast watch-page metadata extraction
    try:
        resp = httpx.get(
            f"https://www.youtube.com/watch?v={video_id}",
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            timeout=3.0,
        )
        if resp.status_code == 200:
            match = re.search(r"ytInitialPlayerResponse\s*=\s*(\{.*?\});", resp.text)
            if match:
                player_data = json.loads(match.group(1))
                vd = player_data.get("videoDetails", {})
                title = vd.get("title", "") or ""
                raw_desc = vd.get("shortDescription", "") or ""
                duration_sec = float(vd.get("lengthSeconds") or 60.0)
    except Exception as exc:
        logger.debug("Watch page fallback extraction failed for %s: %s", video_id, exc)

    cleaned_desc = _clean_video_description(raw_desc)
    if len(cleaned_desc.split()) >= 30:
        logger.info("Using cleaned video description fallback (%d words) for %s", len(cleaned_desc.split()), video_id)
        combined = f"{title}. {cleaned_desc}".strip() if title else cleaned_desc
        return [{"text": combined, "start": 0.0, "duration": duration_sec}]

    # Tier 2: Audio stream speech-to-text via yt-dlp + PyAV + faster-whisper
    try:
        import av
        import numpy as np
        import yt_dlp

        ydl_opts = {
            "format": "worstaudio/bestaudio",
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)
        audio_url = info.get("url")
        if not title:
            title = info.get("title", "") or ""
        if not cleaned_desc:
            cleaned_desc = _clean_video_description(info.get("description", "") or "")

        if len(cleaned_desc.split()) >= 30:
            combined = f"{title}. {cleaned_desc}".strip() if title else cleaned_desc
            return [{"text": combined, "start": 0.0, "duration": float(info.get("duration") or 60.0)}]

        if audio_url:
            container = av.open(audio_url)
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            chunks = []
            total_samples = 0
            max_samples = 60 * 16000
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1)
                    chunks.append(arr)
                    total_samples += len(arr)
                if total_samples >= max_samples:
                    break
            container.close()

            if chunks:
                audio_np = np.concatenate(chunks)[:max_samples].astype(np.float32)
                wmodel = _get_whisper_model()
                segs, _ = wmodel.transcribe(audio_np, task="translate", beam_size=1, vad_filter=True)
                asr_text = " ".join(s.text.strip() for s in segs if s.text).strip()
                if asr_text:
                    full_fallback = f"{title}. {cleaned_desc} {asr_text}".strip()
                    return [{"text": full_fallback, "start": 0.0, "duration": float(info.get("duration") or 60.0)}]
    except Exception as exc:
        logger.warning("Audio ASR fallback failed for %s: %s", video_id, exc)

    if cleaned_desc or title:
        fallback_text = f"{title}. {cleaned_desc}".strip()
        if len(fallback_text.split()) >= 4:
            return [{"text": fallback_text, "start": 0.0, "duration": duration_sec}]

    raise HTTPException(
        status_code=422,
        detail="Unable to extract captions, description, or speech audio from this YouTube video.",
    )
