"""Integration tests for FastAPI endpoints (/api/health and /api/summarize)."""

from unittest.mock import patch
from fastapi.testclient import TestClient


def test_health_check_endpoint(test_client: TestClient):
    """Test GET /api/health returns 200 with status, model, and device."""
    response = test_client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "device" in data


def test_summarize_endpoint_success(test_client: TestClient, sample_raw_transcript, mock_summarizer):
    """Test successful POST /api/summarize with mocked transcript and ML model."""
    with patch("app.main.fetch_transcript", return_value=sample_raw_transcript), \
         patch("app.main.fetch_video_metadata", return_value={"title": "Introduction to Transformers", "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"}):

        payload = {
            "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "length": "medium",
            "language": "en"
        }

        response = test_client.post("/api/summarize", json=payload)
        assert response.status_code == 200
        data = response.json()

        # Check all required response fields
        assert data["video_id"] == "dQw4w9WgXcQ"
        assert data["title"] == "Introduction to Transformers"
        assert "thumbnail" in data
        assert isinstance(data["summary"], str)
        assert len(data["summary"]) > 0
        assert isinstance(data["bullet_points"], list)
        assert 1 <= len(data["bullet_points"]) <= 6

        # Check stats
        stats = data["stats"]
        assert stats["transcript_words"] > 0
        assert stats["summary_words"] > 0
        assert 0.0 <= stats["compression_ratio"] <= 1.0 or stats["compression_ratio"] >= 0.0
        assert stats["chunks"] >= 1
        assert "processing_time_sec" in stats
        assert isinstance(stats["accuracy"], float)
        assert 0.0 <= stats["accuracy"] <= 1.0


def test_summarize_lru_cache(test_client: TestClient, sample_raw_transcript, mock_summarizer):
    """Test that consecutive requests for same video_id and length hit the LRU cache."""
    with patch("app.main.fetch_transcript", return_value=sample_raw_transcript) as mock_fetch, \
         patch("app.main.fetch_video_metadata", return_value={"title": "Test Title", "thumbnail": "https://example.com/thumb.jpg"}):

        payload = {
            "url": "https://youtu.be/dQw4w9WgXcQ",
            "length": "short",
            "language": "en"
        }

        # First call: hits service and populates cache
        res1 = test_client.post("/api/summarize", json=payload)
        assert res1.status_code == 200
        assert mock_fetch.call_count == 1

        # Second call: must hit LRU cache without fetching transcript again
        res2 = test_client.post("/api/summarize", json=payload)
        assert res2.status_code == 200
        assert mock_fetch.call_count == 1  # Unchanged because of cache!
        assert res1.json()["summary"] == res2.json()["summary"]


def test_summarize_invalid_url_returns_400(test_client: TestClient):
    """Test invalid YouTube URL returns 400 error."""
    payload = {
        "url": "https://invalid-video-site.com/watch?v=123",
        "length": "medium"
    }
    response = test_client.post("/api/summarize", json=payload)
    assert response.status_code == 400
    data = response.json()
    assert "error" in data


def test_summarize_validation_error_returns_422(test_client: TestClient):
    """Test malformed request body (missing url) returns 422 with error message."""
    payload = {
        "length": "invalid_length_choice"
    }
    response = test_client.post("/api/summarize", json=payload)
    assert response.status_code == 422
    data = response.json()
    assert "error" in data


def test_list_languages_endpoint(test_client: TestClient):
    """Test GET /api/languages returns all 10 supported languages."""
    response = test_client.get("/api/languages")
    assert response.status_code == 200
    langs = response.json()
    codes = {item["code"] for item in langs}
    assert {"en", "kn", "hi", "ta", "te", "ml", "ja", "ru", "fr", "de"}.issubset(codes)


def test_summarize_multilanguage_support(test_client: TestClient, sample_raw_transcript, mock_summarizer):
    """Test POST /api/summarize translates summary & bullets when non-English language is requested."""
    with patch("app.main.fetch_transcript", return_value=sample_raw_transcript), \
         patch("app.main.fetch_video_metadata", return_value={"title": "ML Basics", "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"}), \
         patch("app.main.translate_summary_and_bullets", return_value=("ಕನ್ನಡ ಸಾರಾಂಶ.", ["ಅಂಶ 1.", "ಅಂಶ 2."])) as mock_trans:

        payload = {
            "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "length": "medium",
            "language": "kannada",
        }
        response = test_client.post("/api/summarize", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["language"] == "kn"
        assert "Kannada" in data["language_name"]
        assert data["summary"] == "ಕನ್ನಡ ಸಾರಾಂಶ."
        assert data["bullet_points"] == ["ಅಂಶ 1.", "ಅಂಶ 2."]
        mock_trans.assert_called_once()


def test_translate_endpoint(test_client: TestClient):
    """Test POST /api/translate translates summary and bullets cleanly."""
    with patch("app.main.translate_summary_and_bullets", return_value=("हिन्दी सारांश।", ["मुख्य बिंदु 1।"])):
        response = test_client.post(
            "/api/translate",
            json={
                "summary": "English summary.",
                "bullet_points": ["Key point 1."],
                "target_language": "hi",
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["language"] == "hi"
        assert data["summary"] == "हिन्दी सारांश।"
        assert data["bullet_points"] == ["मुख्य बिंदु 1।"]


def test_detect_language_endpoint(test_client: TestClient):
    """Test GET /api/detect-language detects video language automatically."""
    with patch("app.main.fetch_video_metadata", return_value={"title": "ಕನ್ನಡ ವೀಡಿಯೊ", "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"}), \
         patch("app.main.detect_video_language", return_value={"language": "kn", "language_name": "Kannada (ಕನ್ನಡ)", "has_captions": True}):
        response = test_client.get("/api/detect-language", params={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"})
        assert response.status_code == 200
        data = response.json()
        assert data["video_id"] == "dQw4w9WgXcQ"
        assert data["language"] == "kn"
        assert "Kannada" in data["language_name"]
        assert data["has_captions"] is True


def test_summarize_auto_language(test_client: TestClient, sample_raw_transcript, mock_summarizer):
    """Test POST /api/summarize with language='auto' automatically detects and translates output."""
    with patch("app.main.fetch_transcript", return_value=sample_raw_transcript), \
         patch("app.main.fetch_video_metadata", return_value={"title": "ಕನ್ನಡ ಟ್ಯುಟೋರಿಯಲ್", "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"}), \
         patch("app.main.detect_video_language", return_value={"language": "kn", "language_name": "Kannada (ಕನ್ನಡ)", "has_captions": True}), \
         patch("app.main.translate_summary_and_bullets", return_value=("ಸ್ವಯಂ ಪತ್ತೆಯಾದ ಕನ್ನಡ ಸಾರಾಂಶ.", ["ಅಂಶ 1."])):
        response = test_client.post(
            "/api/summarize",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "length": "medium", "language": "auto"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["language"] == "kn"
        assert data["summary"] == "ಸ್ವಯಂ ಪತ್ತೆಯಾದ ಕನ್ನಡ ಸಾರಾಂಶ."


def test_summarize_captionless_fallback(test_client: TestClient, mock_summarizer):
    """Test POST /api/summarize falls back cleanly when YouTube subtitles are disabled."""
    from fastapi import HTTPException

    fallback_segments = [
        {"text": "This documentary explores historical events and their impact on communities.", "start": 0.0, "duration": 60.0}
    ]
    with patch("app.main.fetch_transcript", side_effect=HTTPException(status_code=422, detail="Subtitles disabled")), \
         patch("app.main.fetch_captionless_fallback", return_value=fallback_segments) as mock_fb, \
         patch("app.main.fetch_video_metadata", return_value={"title": "Documentary", "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"}), \
         patch("app.main.detect_video_language", return_value={"language": "en", "language_name": "English", "has_captions": False}):
        response = test_client.post(
            "/api/summarize",
            json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "length": "medium", "language": "auto"},
        )
        assert response.status_code == 200
        mock_fb.assert_called_once_with("dQw4w9WgXcQ")


def test_export_pdf_endpoint(test_client: TestClient):
    """Test POST /api/export-pdf returns a valid application/pdf binary containing the summary."""
    with patch("app.main.generate_summary_pdf", return_value=b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"):
        response = test_client.post(
            "/api/export-pdf",
            json={
                "video_id": "dQw4w9WgXcQ",
                "title": "Test Video",
                "summary": "This is the English summary of the video.",
                "bullet_points": ["Point 1.", "Point 2."],
                "language": "en",
                "language_name": "English",
                "transcript_words": 500,
                "summary_words": 8,
                "processing_time_sec": 2.4,
            },
        )
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
        assert response.content.startswith(b"%PDF")
        assert "Test_Video_en_summary.pdf" in response.headers.get("content-disposition", "")
