"""Unit tests for YouTube URL parsing and transcript fetching."""

from unittest.mock import MagicMock, patch
import pytest
from fastapi import HTTPException
from youtube_transcript_api import YouTubeTranscriptApi
from app.services.youtube import (
    extract_video_id,
    fetch_transcript,
    fetch_video_metadata,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    TooManyRequests,
)


class TestYouTubeURLParsing:
    """Tests for extract_video_id covering all URL variations."""

    def test_standard_watch_url(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_standard_watch_with_extra_params(self):
        url = "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s&feature=share"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_mobile_watch_url(self):
        url = "https://m.youtube.com/watch?v=dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_shortlink_youtu_be(self):
        url = "https://youtu.be/dQw4w9WgXcQ?si=abcdef123456"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_embed_url(self):
        url = "https://www.youtube.com/embed/dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_shorts_url(self):
        url = "https://www.youtube.com/shorts/dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_v_path_url(self):
        url = "https://www.youtube.com/v/dQw4w9WgXcQ"
        assert extract_video_id(url) == "dQw4w9WgXcQ"

    def test_standalone_video_id(self):
        assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"

    def test_invalid_url_raises_400(self):
        with pytest.raises(HTTPException) as exc_info:
            extract_video_id("https://vimeo.com/123456789")
        assert exc_info.value.status_code == 400

    def test_empty_string_raises_400(self):
        with pytest.raises(HTTPException) as exc_info:
            extract_video_id("")
        assert exc_info.value.status_code == 400

    def test_missing_video_id_raises_400(self):
        with pytest.raises(HTTPException) as exc_info:
            extract_video_id("https://www.youtube.com/watch")
        assert exc_info.value.status_code == 400


LIST_METHOD = "list" if hasattr(YouTubeTranscriptApi, "list") else "list_transcripts"


class TestYouTubeTranscriptFetching:
    """Tests for fetch_transcript mocking youtube-transcript-api."""

    def test_fetch_manual_transcript_success(self):
        mock_transcript = MagicMock()
        mock_transcript.language_code = "en"
        mock_transcript.fetch.return_value = [
            {"text": "Hello world", "start": 0.0, "duration": 2.0}
        ]

        mock_transcript_list = MagicMock()
        mock_transcript_list.find_manually_created_transcript.return_value = mock_transcript

        with patch.object(YouTubeTranscriptApi, LIST_METHOD, return_value=mock_transcript_list):
            result = fetch_transcript("dQw4w9WgXcQ", preferred_lang="en")
            assert len(result) == 1
            assert result[0]["text"] == "Hello world"
            mock_transcript_list.find_manually_created_transcript.assert_called_once()

    def test_fetch_generated_transcript_fallback(self):
        mock_transcript = MagicMock()
        mock_transcript.language_code = "en"
        mock_transcript.fetch.return_value = [{"text": "Auto caption text", "start": 1.0, "duration": 2.0}]

        mock_transcript_list = MagicMock()
        mock_transcript_list.find_manually_created_transcript.side_effect = NoTranscriptFound("dQw4w9WgXcQ", ["en"], mock_transcript_list)
        mock_transcript_list.find_generated_transcript.return_value = mock_transcript

        with patch.object(YouTubeTranscriptApi, LIST_METHOD, return_value=mock_transcript_list):
            result = fetch_transcript("dQw4w9WgXcQ", preferred_lang="en")
            assert result[0]["text"] == "Auto caption text"

    def test_fetch_translation_fallback(self):
        mock_foreign_transcript = MagicMock()
        mock_foreign_transcript.is_translatable = True
        mock_translated_transcript = MagicMock()
        mock_translated_transcript.language_code = "en"
        mock_translated_transcript.fetch.return_value = [{"text": "Translated English", "start": 0.0, "duration": 1.5}]
        mock_foreign_transcript.translate.return_value = mock_translated_transcript

        mock_transcript_list = MagicMock()
        mock_transcript_list.find_manually_created_transcript.side_effect = NoTranscriptFound("dQw4w9WgXcQ", ["en"], mock_transcript_list)
        mock_transcript_list.find_generated_transcript.side_effect = NoTranscriptFound("dQw4w9WgXcQ", ["en"], mock_transcript_list)
        mock_transcript_list.__iter__.return_value = [mock_foreign_transcript]

        with patch.object(YouTubeTranscriptApi, LIST_METHOD, return_value=mock_transcript_list):
            result = fetch_transcript("dQw4w9WgXcQ", preferred_lang="en")
            assert result[0]["text"] == "Translated English"

    def test_video_unavailable_raises_404(self):
        with patch.object(YouTubeTranscriptApi, LIST_METHOD, side_effect=VideoUnavailable("dQw4w9WgXcQ")):
            with pytest.raises(HTTPException) as exc_info:
                fetch_transcript("dQw4w9WgXcQ")
            assert exc_info.value.status_code == 404

    def test_transcripts_disabled_raises_422(self):
        with patch.object(YouTubeTranscriptApi, LIST_METHOD, side_effect=TranscriptsDisabled("dQw4w9WgXcQ")):
            with pytest.raises(HTTPException) as exc_info:
                fetch_transcript("dQw4w9WgXcQ")
            assert exc_info.value.status_code == 422

    def test_rate_limit_raises_503(self):
        with patch.object(YouTubeTranscriptApi, LIST_METHOD, side_effect=TooManyRequests("dQw4w9WgXcQ")):
            with pytest.raises(HTTPException) as exc_info:
                fetch_transcript("dQw4w9WgXcQ")
            assert exc_info.value.status_code == 503


def test_fetch_video_metadata():
    metadata = fetch_video_metadata("dQw4w9WgXcQ")
    assert "thumbnail" in metadata
    assert "https://img.youtube.com/vi/dQw4w9WgXcQ" in metadata["thumbnail"]
