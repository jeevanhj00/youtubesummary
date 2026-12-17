"""Pytest fixtures for mocking external dependencies (YouTube API, PyTorch model)."""

from typing import Any, Dict, List
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.summarizer import summarizer_service


@pytest.fixture
def test_client() -> TestClient:
    """FastAPI test client instance."""
    with TestClient(app) as client:
        yield client


@pytest.fixture
def sample_raw_transcript() -> List[Dict[str, Any]]:
    """Sample raw transcript segments with tags and timing."""
    return [
        {"text": "[Music] Hello everyone.", "start": 0.0, "duration": 2.0},
        {"text": "Welcome back to another tutorial on machine learning.", "start": 2.1, "duration": 3.0},
        {"text": "[Applause]", "start": 5.2, "duration": 1.0},
        {"text": "Today we are exploring deep neural networks and transformer architectures.", "start": 6.5, "duration": 4.0},
        {"text": "These models have completely revolutionized natural language processing.", "start": 11.0, "duration": 3.5},
        {"text": "In conclusion, transformers are the foundation of modern artificial intelligence.", "start": 15.0, "duration": 4.0},
    ]


@pytest.fixture
def mock_summarizer():
    """Mock the summarizer service to avoid downloading large ML models during testing."""
    original_loaded = summarizer_service._is_loaded
    original_tokenizer = summarizer_service.tokenizer
    original_model = summarizer_service.model
    original_summarize = summarizer_service.summarize_transcript
    original_generate_text = summarizer_service.generate_text

    # Setup mock tokenizer
    mock_tok = MagicMock()
    mock_tok.encode.side_effect = lambda text, **kw: [101] * len(text.split())
    mock_tok.decode.return_value = "This is a concise mock summary of the video content."

    summarizer_service._is_loaded = True
    summarizer_service.tokenizer = mock_tok
    summarizer_service.model = MagicMock()
    summarizer_service.cache.clear()

    # Mock summarize_transcript method
    def fake_summarize(cleaned_transcript: str, length_option: Any):
        summary_text = (
            "This video explains deep learning and transformer architectures. "
            "Transformers have revolutionized modern natural language processing. "
            "Attention mechanisms enable models to capture long-range dependencies efficiently. "
            "The authors conclude that modern AI relies heavily on scalable transformer models. "
            "Overall, this provides a comprehensive introduction for beginners and practitioners."
        )
        return summary_text, 1

    def fake_generate_text(prompt: str, min_length: int = 20, max_new_tokens: int = 120, max_input_tokens: Any = None):
        return (
            "Machine learning and transformer architectures use self-attention to process sequential data in parallel. "
            "Backpropagation and layered neural networks enable hierarchical feature learning for modern AI."
        )

    summarizer_service.summarize_transcript = fake_summarize
    summarizer_service.generate_text = fake_generate_text

    yield summarizer_service

    # Teardown
    summarizer_service._is_loaded = original_loaded
    summarizer_service.tokenizer = original_tokenizer
    summarizer_service.model = original_model
    summarizer_service.summarize_transcript = original_summarize
    summarizer_service.generate_text = original_generate_text
    summarizer_service.cache.clear()
