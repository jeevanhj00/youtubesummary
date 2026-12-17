"""Pydantic data schemas for API requests, responses, translation, and statistics."""

from enum import Enum
from typing import Any, Dict, List, Optional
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
    accuracy: Optional[float] = Field(
        default=None,
        description="Real salience-grounding classification accuracy (0.0 to 1.0) computed via scikit-learn",
    )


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


# ---------------------------------------------------------------------------
# Feature 1: Model Evaluation Dashboard Schemas
# ---------------------------------------------------------------------------

class ClassificationMode(str, Enum):
    """Supported classification granularity for summary-quality evaluation."""

    BINARY = "binary"
    MULTICLASS = "multiclass"


class BenchmarkVideoItem(BaseModel):
    """Metadata for a single annotated benchmark video."""

    video_id: str
    title: str
    category: str
    word_count: int
    has_reference: bool


class EvaluateSingleRequest(BaseModel):
    """Request payload for single-video model evaluation."""

    url: str = Field(..., min_length=1, description="YouTube video URL, ID, or benchmark video ID")
    reference_summary: Optional[str] = Field(
        default=None,
        description="Optional human reference summary for ground-truth comparison",
    )
    length: SummaryLength = Field(default=SummaryLength.MEDIUM)
    classification_mode: ClassificationMode = Field(default=ClassificationMode.BINARY)


class EvaluateBatchRequest(BaseModel):
    """Request payload for multi-video model evaluation."""

    urls: List[str] = Field(default_factory=list, description="List of YouTube URLs or benchmark video IDs")
    use_benchmark: bool = Field(default=True, description="Evaluate annotated benchmark dataset when urls is empty")
    reference_summaries: List[Optional[str]] = Field(default_factory=list)
    length: SummaryLength = Field(default=SummaryLength.MEDIUM)
    classification_mode: ClassificationMode = Field(default=ClassificationMode.BINARY)


class ClassBreakdownItem(BaseModel):
    """Per-class TP, TN, FP, FN and support counts."""

    label: str
    tp: int
    tn: int
    fp: int
    fn: int
    support: int


class ConfusionMatrixData(BaseModel):
    """Confusion matrix values, TP/TN/FP/FN breakdown, and rendered heatmap."""

    matrix: List[List[int]]
    labels: List[str]
    tp: int
    tn: int
    fp: int
    fn: int
    total_samples: int
    per_class: List[ClassBreakdownItem] = Field(default_factory=list)
    heatmap_base64: str


class PerVideoEvalItem(BaseModel):
    """Per-video summary and classification metrics."""

    video_id: str
    title: str
    units_evaluated: int
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    generated_summary: str
    reference_summary: Optional[str] = None


class ActualVsPredictedItem(BaseModel):
    """Single unit row comparing ground-truth actual class vs model-predicted class."""

    video_id: str
    video_title: str
    unit_index: int
    sentence: str
    actual_label: str
    predicted_label: str
    outcome: str


class FailedEvalItem(BaseModel):
    """Skipped or failed video entry in batch evaluation."""

    target: str
    error: str


class EvaluationResponse(BaseModel):
    """Complete model evaluation response containing the 5 required metrics."""

    evaluation_scope: str
    classification_mode: str
    model_name: str
    ground_truth_source: str
    methodology: str
    videos_evaluated: int
    failed_videos: List[FailedEvalItem] = Field(default_factory=list)
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: ConfusionMatrixData
    per_video_results: List[PerVideoEvalItem]
    actual_vs_predicted: List[ActualVsPredictedItem]


# ---------------------------------------------------------------------------
# Feature 2: Educational Study Notes Schemas
# ---------------------------------------------------------------------------

class StudyNotesRequest(BaseModel):
    """Request payload for educational study notes generation."""

    url: str = Field(..., min_length=1, description="YouTube video URL or video ID")
    force_generate: bool = Field(
        default=False,
        description="Optional override to force notes generation even if educational check is uncertain",
    )


class ConceptItem(BaseModel):
    heading: str
    explanation: str


class DefinitionItem(BaseModel):
    term: str
    definition: str


class ExplanationSection(BaseModel):
    section_title: str
    content: str


class FormulaItem(BaseModel):
    formula: str
    explanation: str


class AdvantagesDisadvantages(BaseModel):
    advantages: List[str] = Field(default_factory=list)
    disadvantages: List[str] = Field(default_factory=list)


class TechnicalTermItem(BaseModel):
    term: str
    context: str


class StudyNotesData(BaseModel):
    """Structured academic study notes payload (sections included when supported by content)."""

    topic_name: str
    introduction: str
    important_concepts: List[ConceptItem] = Field(default_factory=list)
    definitions: List[DefinitionItem] = Field(default_factory=list)
    key_points: List[str] = Field(default_factory=list)
    detailed_explanations: List[ExplanationSection] = Field(default_factory=list)
    examples: List[str] = Field(default_factory=list)
    important_formulas: List[FormulaItem] = Field(default_factory=list)
    advantages_and_disadvantages: Optional[AdvantagesDisadvantages] = None
    important_technical_terms: List[TechnicalTermItem] = Field(default_factory=list)
    summary: str = ""
    important_points_to_remember: List[str] = Field(default_factory=list)
    highlighted_keywords: List[str] = Field(default_factory=list)
    included_sections: List[str] = Field(default_factory=list)
    sections_processed: int = 1


class StudyNotesResponse(BaseModel):
    """Response payload for study notes endpoint."""

    video_id: str
    title: Optional[str] = None
    thumbnail: str
    is_educational: bool
    confidence: float
    detected_categories: List[str] = Field(default_factory=list)
    message: str
    notes: Optional[StudyNotesData] = None
    markdown: str = ""
    transcript_words: int = 0
    processing_time_sec: float = 0.0


class NotesExportRequest(BaseModel):
    """Request payload for exporting generated study notes to PDF or DOCX."""

    video_id: str
    title: Optional[str] = None
    detected_categories: List[str] = Field(default_factory=list)
    notes: Dict[str, Any]
