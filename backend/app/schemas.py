"""Pydantic data schemas for API requests, responses, translation, and statistics."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class SummaryLength(str, Enum):
    """Supported summary length options."""

    SHORT = "short"
    MEDIUM = "medium"
    DETAILED = "detailed"


class SummarizeRequest(BaseModel):
    """Request payload for video summarization endpoint."""

    url: str = Field(
        ...,
        description="YouTube video URL in any standard format (watch?v=, youtu.be/, /embed/, /shorts/)",
        examples=["https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
    )
    length: SummaryLength = Field(
        default=SummaryLength.MEDIUM,
        description="Summary verbosity: 'short', 'medium', or 'detailed'",
    )
    language: str = Field(
        default="auto",
        description="Target output language code or 'auto' to auto-detect from the video",
    )


class SummaryStats(BaseModel):
    """Performance and compression statistics for the generated summary."""

    transcript_words: int = Field(..., description="Total word count of the cleaned input transcript")
    summary_words: int = Field(..., description="Total word count of the generated abstractive summary")
    compression_ratio: float = Field(
        ...,
        description="Compression ratio of summary to transcript (summary_words / transcript_words, rounded to 4 decimals)",
    )
    chunks: int = Field(..., description="Number of text chunks in the transcript")
    processing_time_sec: float = Field(..., description="Total elapsed processing time in seconds")


class SummarizeResponse(BaseModel):
    """Full response model for video summarization."""

    video_id: str = Field(..., description="11-character YouTube video ID")
    title: Optional[str] = Field(None, description="Video title fetched via oEmbed (or null if unavailable)")
    thumbnail: str = Field(..., description="High quality thumbnail URL for the video")
    summary: str = Field(..., description="Generated abstractive summary text in target language")
    bullet_points: List[str] = Field(..., description="Key takeaway bullet points in target language")
    language: str = Field(default="en", description="ISO code of the output summary language")
    language_name: str = Field(default="English", description="Human-readable name of the output language")
    stats: SummaryStats = Field(..., description="Processing statistics and compression metrics")


class TranslateRequest(BaseModel):
    """Request payload for fast translation of an existing summary and bullet points."""

    summary: str = Field(..., min_length=1, description="English or source summary text")
    bullet_points: List[str] = Field(default_factory=list, description="List of bullet points to translate")
    target_language: str = Field(..., description="Target language code or name")
    source_language: str = Field(default="auto", description="Source language code (defaults to auto)")


class TranslateResponse(BaseModel):
    """Response payload for translated summary and bullet points."""

    language: str
    language_name: str
    summary: str
    bullet_points: List[str]
    processing_time_sec: float


class LanguageInfo(BaseModel):
    """Metadata for a supported output language."""

    code: str
    name: str
    native_name: str


class DetectLanguageResponse(BaseModel):
    """Response payload for automatic video language detection."""

    video_id: str
    language: str
    language_name: str
    title: Optional[str] = None
    has_captions: Optional[bool] = None


class PdfExportRequest(BaseModel):
    """Request payload for server-side PDF report generation."""

    video_id: str
    title: Optional[str] = None
    summary: str = Field(..., min_length=1)
    bullet_points: List[str] = Field(default_factory=list)
    language: str = "en"
    language_name: str = "English"
    transcript_words: int = 0
    summary_words: int = 0
    processing_time_sec: float = 0.0


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(default="ok", description="Server status indicator")
    model: str = Field(..., description="Currently loaded Hugging Face model identifier")
    device: str = Field(..., description="Execution device: 'cuda' or 'cpu'")


class ErrorResponse(BaseModel):
    """Standardized error response payload."""

    error: str = Field(..., description="Description of the error that occurred")
