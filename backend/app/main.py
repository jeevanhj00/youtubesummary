"""FastAPI application entry point with lifespan, CORS, multi-language translation, thumbnail proxy, and endpoints."""

import asyncio
import logging
import os
import time
import urllib.request
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.schemas import (
    DetectLanguageResponse,
    ErrorResponse,
    HealthResponse,
    LanguageInfo,
    PdfExportRequest,
    SummarizeRequest,
    SummarizeResponse,
    SummaryStats,
    TranslateRequest,
    TranslateResponse,
)
from app.services.pdf_export import generate_summary_pdf, safe_pdf_filename
from app.services.preprocess import clean_transcript, distill_long_transcript, extract_bullet_points
from app.services.summarizer import summarizer_service
from app.services.translator import (
    SUPPORTED_LANGUAGES,
    get_language_display_name,
    is_auto_language,
    normalize_language_code,
    translate_summary_and_bullets,
    translate_text,
)
from app.services.youtube import (
    detect_video_language,
    extract_video_id,
    fetch_captionless_fallback,
    fetch_transcript,
    fetch_video_metadata,
)

logging.basicConfig(
    level=logging.DEBUG if settings.DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("app.main")

HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan: loads ML model once at startup and frees resources on shutdown."""
    logger.info("Initializing application startup...")
    logger.info("Configured Model: %s", settings.MODEL_NAME)
    logger.info("Target Device: %s", summarizer_service.device)

    try:
        await run_in_threadpool(summarizer_service.load_model)
    except Exception as e:
        logger.error("Failed to load model at startup: %s", e)

    yield

    logger.info("Application shutting down. Clearing cache...")
    summarizer_service.cache.clear()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Fast Abstractive Summarization of YouTube Videos using LaMini-Flan-T5 LLM with Multi-Language Support",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r".*",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "index.html")
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def serve_frontend():
    """Serve the modern interactive web application interface."""
    if os.path.exists(FRONTEND_INDEX):
        return FileResponse(FRONTEND_INDEX)
    return HTMLResponse("<h2>Frontend index.html not found.</h2>")


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Format HTTPExceptions into uniform JSON error response."""
    return JSONResponse(status_code=exc.status_code, content={"error": str(exc.detail)})


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Format request validation errors into uniform JSON error response."""
    errors = exc.errors()
    msg = "; ".join([f"{err.get('loc', ['field'])[-1]}: {err.get('msg', 'invalid')}" for err in errors])
    return JSONResponse(status_code=HTTP_422, content={"error": f"Validation Error: {msg}"})


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all unhandled exception handler returning standardized JSON error."""
    logger.exception("Unhandled server exception: %s", exc)
    message = str(exc) if settings.DEBUG else "An unexpected internal server error occurred."
    return JSONResponse(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, content={"error": message})


@app.get(
    "/api/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check and model status",
)
async def health_check():
    """Return operational status, loaded model name, and active execution device."""
    return HealthResponse(
        status="ok",
        model=summarizer_service.model_name,
        device=summarizer_service.device,
    )


@app.get(
    "/api/languages",
    response_model=List[LanguageInfo],
    tags=["Localization"],
    summary="List all supported summary output languages",
)
async def list_languages():
    """Return supported target languages with ISO codes and native names."""
    return [LanguageInfo(**lang) for lang in SUPPORTED_LANGUAGES]


@app.get(
    "/api/detect-language",
    response_model=DetectLanguageResponse,
    tags=["Localization"],
    summary="Automatically detect the language of a YouTube video from its URL",
)
async def detect_language_endpoint(url: str):
    """Detect video language automatically when a YouTube URL is pasted."""
    video_id = extract_video_id(url)
    metadata = await run_in_threadpool(fetch_video_metadata, video_id)
    detected = await run_in_threadpool(detect_video_language, video_id, metadata.get("title"))
    return DetectLanguageResponse(
        video_id=video_id,
        language=detected["language"],
        language_name=detected["language_name"],
        title=metadata.get("title"),
        has_captions=detected.get("has_captions"),
    )


@app.get(
    "/api/thumbnail/{video_id}",
    tags=["Media"],
    summary="Same-origin proxy for YouTube video thumbnail (used for crisp PDF export)",
)
async def proxy_thumbnail(video_id: str):
    """Fetch and serve YouTube thumbnail from same origin to avoid CORS taint during PDF rendering."""
    clean_id = extract_video_id(video_id)
    for quality in ("hqdefault.jpg", "mqdefault.jpg"):
        url = f"https://img.youtube.com/vi/{clean_id}/{quality}"
        try:
            def _fetch_img():
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    return resp.read(), resp.headers.get_content_type() or "image/jpeg"

            data, content_type = await run_in_threadpool(_fetch_img)
            return Response(
                content=data,
                media_type=content_type,
                headers={"Cache-Control": "public, max-age=86400"},
            )
        except Exception:
            continue
    raise HTTPException(status_code=404, detail="Thumbnail unavailable")


@app.post(
    "/api/translate",
    response_model=TranslateResponse,
    tags=["Localization"],
    summary="Translate an existing summary and bullet points into a target language",
)
async def translate_summary(req: TranslateRequest):
    """Fast translation endpoint for instant language switching in the UI."""
    start_time = time.time()
    target_code = normalize_language_code(req.target_language)
    translated_summary, translated_bullets = await run_in_threadpool(
        translate_summary_and_bullets,
        req.summary,
        req.bullet_points,
        target_code,
        req.source_language,
    )
    return TranslateResponse(
        language=target_code,
        language_name=get_language_display_name(target_code),
        summary=translated_summary,
        bullet_points=translated_bullets,
        processing_time_sec=round(time.time() - start_time, 2),
    )


@app.post(
    "/api/export-pdf",
    tags=["Export"],
    summary="Generate and download a formatted PDF report containing the video summary",
)
async def export_summary_pdf(req: PdfExportRequest):
    """Generate a crisp, selectable-text A4 PDF containing the summary and takeaways."""
    pdf_bytes = await run_in_threadpool(
        generate_summary_pdf,
        req.video_id,
        req.title,
        req.summary,
        req.bullet_points,
        req.language_name,
        req.transcript_words,
        req.summary_words or len(req.summary.split()),
        req.processing_time_sec,
    )
    filename = safe_pdf_filename(req.title, req.video_id, req.language)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


def _is_mostly_non_ascii(text: str) -> bool:
    """Detect whether a transcript is primarily non-Latin (e.g. Hindi, Kannada, Japanese, Russian)."""
    if not text:
        return False
    sample = text[:600]
    non_ascii = sum(1 for ch in sample if ord(ch) > 127)
    return non_ascii > max(15, len(sample) * 0.15)


@app.post(
    "/api/summarize",
    response_model=SummarizeResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid URL or missing video ID"},
        404: {"model": ErrorResponse, "description": "Video unavailable or private"},
        422: {"model": ErrorResponse, "description": "Transcripts disabled or none found"},
        503: {"model": ErrorResponse, "description": "YouTube rate limit or IP blocked"},
    },
    tags=["Summarization"],
    summary="Generate abstractive summary for a YouTube video in any supported language",
)
async def summarize_video(req: SummarizeRequest):
    """Fast (<10s) multi-language summarization pipeline."""
    start_time = time.time()

    # Step 1: Extract video ID and check if auto-detect is requested
    video_id = extract_video_id(req.url)
    auto_mode = is_auto_language(req.language)
    requested_cache_key = (video_id, req.length.value, "__auto__" if auto_mode else normalize_language_code(req.language))

    # Step 2: Check full localized LRU cache
    cached_data = summarizer_service.cache.get(requested_cache_key)
    if cached_data:
        logger.info("Cache hit for video '%s' (%s)", video_id, requested_cache_key[2])
        cached_copy = dict(cached_data)
        cached_stats = dict(cached_copy["stats"])
        cached_stats["processing_time_sec"] = round(time.time() - start_time, 4)
        cached_copy["stats"] = SummaryStats(**cached_stats)
        return SummarizeResponse(**cached_copy)

    # Step 3: Fetch English transcript (or auto-translated English) & video metadata concurrently
    base_cache_key = (video_id, req.length.value, "__base_en__")
    base_cached = summarizer_service.cache.get(base_cache_key)

    if base_cached and not auto_mode:
        target_lang = normalize_language_code(req.language)
        lang_display = get_language_display_name(target_lang)
        translated_summary, translated_bullets = await run_in_threadpool(
            translate_summary_and_bullets,
            base_cached["summary"],
            base_cached["bullet_points"],
            target_lang,
            "en",
        )
        base_stats = dict(base_cached["stats"])
        base_stats["processing_time_sec"] = round(time.time() - start_time, 2)
        payload = {
            "video_id": video_id,
            "title": base_cached["title"],
            "thumbnail": base_cached["thumbnail"],
            "summary": translated_summary,
            "bullet_points": translated_bullets,
            "language": target_lang,
            "language_name": lang_display,
            "stats": SummaryStats(**base_stats),
        }
        summarizer_service.cache.put((video_id, req.length.value, target_lang), payload)
        return SummarizeResponse(**payload)

    async def _fetch_transcript_safe():
        try:
            return await asyncio.wait_for(
                run_in_threadpool(fetch_transcript, video_id, "en"),
                timeout=3.5,
            )
        except asyncio.TimeoutError:
            logger.warning("YouTube transcript fetch timed out (>3.5s) for '%s'; using fast fallback...", video_id)
            return await run_in_threadpool(fetch_captionless_fallback, video_id)
        except HTTPException as exc:
            if exc.status_code in (422, 503):
                logger.info("Captions unavailable for '%s' (%s); using captionless fallback...", video_id, exc.detail)
                return await run_in_threadpool(fetch_captionless_fallback, video_id)
            raise

    raw_segments, metadata = await asyncio.gather(
        _fetch_transcript_safe(),
        run_in_threadpool(fetch_video_metadata, video_id),
    )

    if auto_mode:
        detected = await run_in_threadpool(detect_video_language, video_id, metadata.get("title"))
        target_lang = detected["language"]
    else:
        target_lang = normalize_language_code(req.language)
    lang_display = get_language_display_name(target_lang)

    # Step 4: Clean transcript text
    cleaned_transcript = clean_transcript(raw_segments)
    if not cleaned_transcript:
        raise HTTPException(
            status_code=HTTP_422,
            detail="Transcript contained no readable spoken dialogue.",
        )

    # Step 4b: If transcript is non-English (no English track available), distill and translate to English
    model_input_text = cleaned_transcript
    if _is_mostly_non_ascii(cleaned_transcript):
        distilled_native = distill_long_transcript(
            cleaned_transcript,
            tokenizer=summarizer_service.tokenizer,
            max_input_tokens=settings.MAX_INPUT_TOKENS,
        )
        model_input_text = await run_in_threadpool(translate_text, distilled_native, "en", "auto")

    # Step 5: Fast abstractive summarization in background threadpool
    summary_en, total_chunks = await run_in_threadpool(
        summarizer_service.summarize_transcript,
        model_input_text,
        req.length,
    )

    if not summary_en:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to generate abstractive summary from transcript.",
        )

    # Step 6: Extract 4-6 informative bullet points while text is in English
    bullets_en = extract_bullet_points(summary_en, min_bullets=4, max_bullets=6)

    # Step 7: Compute base English stats and cache base English response
    transcript_words = len(cleaned_transcript.split())
    summary_words_en = len(summary_en.split())
    compression_ratio_en = round(summary_words_en / max(1, transcript_words), 4)
    thumbnail_url = metadata.get("thumbnail") or f"https://img.youtube.com/vi/{video_id}/hqdefault.jpg"

    base_payload = {
        "video_id": video_id,
        "title": metadata.get("title"),
        "thumbnail": thumbnail_url,
        "summary": summary_en,
        "bullet_points": bullets_en,
        "language": "en",
        "language_name": "English",
        "stats": {
            "transcript_words": transcript_words,
            "summary_words": summary_words_en,
            "compression_ratio": compression_ratio_en,
            "chunks": total_chunks,
            "processing_time_sec": round(time.time() - start_time, 2),
        },
    }
    summarizer_service.cache.put(base_cache_key, base_payload)
    summarizer_service.cache.put((video_id, req.length.value, "en"), {
        **base_payload,
        "stats": SummaryStats(**base_payload["stats"]),
    })

    # Step 8: Translate summary and bullets to target language if non-English
    if target_lang != "en":
        final_summary, final_bullets = await run_in_threadpool(
            translate_summary_and_bullets,
            summary_en,
            bullets_en,
            target_lang,
            "en",
        )
    else:
        final_summary, final_bullets = summary_en, bullets_en

    summary_words = len(final_summary.split())
    compression_ratio = round(summary_words / max(1, transcript_words), 4)
    elapsed_sec = round(time.time() - start_time, 2)

    stats = SummaryStats(
        transcript_words=transcript_words,
        summary_words=summary_words,
        compression_ratio=compression_ratio,
        chunks=total_chunks,
        processing_time_sec=elapsed_sec,
    )

    response_payload = {
        "video_id": video_id,
        "title": metadata.get("title"),
        "thumbnail": thumbnail_url,
        "summary": final_summary,
        "bullet_points": final_bullets,
        "language": target_lang,
        "language_name": lang_display,
        "stats": stats,
    }

    summarizer_service.cache.put((video_id, req.length.value, target_lang), response_payload)
    if auto_mode:
        summarizer_service.cache.put((video_id, req.length.value, "__auto__"), response_payload)
    return SummarizeResponse(**response_payload)
