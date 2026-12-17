"""Tests for Feature 1 (Model Evaluation Dashboard) and Feature 2 (Educational Study Notes + PDF/DOCX)."""

import io
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient

from app.services.docx_export import generate_study_notes_docx
from app.services.notes_generator import detect_educational_content, generate_study_notes


class TestModelEvaluationDashboard:
    """Tests for /api/evaluate/* endpoints using scikit-learn, pandas, numpy, matplotlib/seaborn."""

    def test_benchmark_list_endpoint(self, test_client: TestClient):
        res = test_client.get("/api/evaluate/benchmark")
        assert res.status_code == 200
        items = res.json()
        assert isinstance(items, list)
        assert len(items) >= 5
        assert all({"video_id", "title", "category", "word_count", "has_reference"}.issubset(i.keys()) for i in items)

    def test_evaluate_single_benchmark_binary(self, test_client: TestClient, mock_summarizer):
        res = test_client.post(
            "/api/evaluate/single",
            json={
                "url": "bench_ml_transformers",
                "length": "medium",
                "classification_mode": "binary",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["evaluation_scope"] == "single"
        assert data["classification_mode"] == "binary"
        assert 0.0 <= data["accuracy"] <= 1.0
        assert 0.0 <= data["precision"] <= 1.0
        assert 0.0 <= data["recall"] <= 1.0
        assert 0.0 <= data["f1_score"] <= 1.0

        cm = data["confusion_matrix"]
        assert len(cm["matrix"]) == 2
        assert len(cm["matrix"][0]) == 2
        assert cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"] == cm["total_samples"]
        assert cm["heatmap_base64"].startswith("data:image/png;base64,")
        assert len(data["actual_vs_predicted"]) == cm["total_samples"]

    def test_evaluate_single_live_url_multiclass(self, test_client: TestClient, sample_raw_transcript, mock_summarizer):
        with patch("app.services.evaluation.fetch_transcript", return_value=sample_raw_transcript), \
             patch("app.services.evaluation.fetch_video_metadata", return_value={"title": "Transformers Lecture", "thumbnail": "https://img.youtube.com/vi/aircAruvnKk/hqdefault.jpg"}):
            res = test_client.post(
                "/api/evaluate/single",
                json={
                    "url": "https://www.youtube.com/watch?v=aircAruvnKk",
                    "length": "medium",
                    "classification_mode": "multiclass",
                },
            )
            assert res.status_code == 200
            data = res.json()
            assert data["classification_mode"] == "multiclass"
            cm = data["confusion_matrix"]
            assert len(cm["matrix"]) == 3
            assert len(cm["labels"]) == 3
            assert len(cm["per_class"]) == 3
            assert cm["heatmap_base64"].startswith("data:image/png;base64,")

    def test_evaluate_batch_benchmark_videos(self, test_client: TestClient, mock_summarizer):
        res = test_client.post(
            "/api/evaluate/batch",
            json={
                "urls": ["bench_ml_transformers", "bench_python_opt", "bench_dsa_graphs"],
                "use_benchmark": True,
                "length": "medium",
                "classification_mode": "binary",
            },
        )
        assert res.status_code == 200
        data = res.json()
        assert data["evaluation_scope"] == "multiple"
        assert data["videos_evaluated"] == 3
        assert len(data["per_video_results"]) == 3
        assert data["confusion_matrix"]["total_samples"] >= 20


class TestEducationalDetectionAndStudyNotes:
    """Tests for educational video detection, structured study notes, and PDF/DOCX export."""

    def test_detects_educational_video(self):
        transcript = (
            "In this Computer Science lecture, we study graph algorithms and BFS traversal. "
            "A graph is defined as vertices connected by edges with O(V + E) time complexity. "
            "For example, Breadth-First Search finds shortest paths in unweighted graphs."
        )
        res = detect_educational_content("Graph Algorithms Tutorial - BFS and DFS", transcript)
        assert res["is_educational"] is True
        assert "Computer Science" in res["detected_categories"]
        assert res["confidence"] > 0.5

    def test_detects_non_educational_music_video(self):
        transcript = (
            "We're no strangers to love, you know the rules and so do I. "
            "Never gonna give you up, never gonna let you down, never gonna run around and desert you."
        )
        res = detect_educational_content("Rick Astley - Never Gonna Give You Up (Official Music Video)", transcript)
        assert res["is_educational"] is False
        assert res["detected_categories"] == []
        assert "educational" in res["message"].lower()

    def test_study_notes_endpoint_educational_video(self, test_client: TestClient, mock_summarizer):
        ed_segments = [
            {"text": "Welcome to Computer Science lecture on graph algorithms.", "start": 0.0, "duration": 3.0},
            {"text": "A graph is defined as a collection of vertices connected by edges.", "start": 3.1, "duration": 4.0},
            {"text": "Breadth-First Search runs in O(V + E) time complexity using a FIFO queue.", "start": 7.2, "duration": 4.5},
            {"text": "For example, GPS navigation models roads as graph edges and intersections as vertices.", "start": 11.8, "duration": 4.5},
            {"text": "The main advantage of BFS is guaranteeing the shortest path in unweighted graphs.", "start": 16.4, "duration": 4.2},
            {"text": "A key limitation of Dijkstra's algorithm is failing when negative edge weights exist.", "start": 20.7, "duration": 4.2},
        ]
        with patch("app.main.fetch_transcript", return_value=ed_segments), \
             patch("app.main.fetch_video_metadata", return_value={"title": "Graph Algorithms Lecture", "thumbnail": "https://img.youtube.com/vi/aircAruvnKk/hqdefault.jpg"}):
            res = test_client.post(
                "/api/study-notes",
                json={"url": "https://www.youtube.com/watch?v=aircAruvnKk"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["is_educational"] is True
            assert data["notes"] is not None
            notes = data["notes"]
            assert notes["topic_name"] == "Graph Algorithms Lecture"
            assert len(notes["important_concepts"]) >= 1
            assert len(notes["definitions"]) >= 1
            assert len(notes["examples"]) >= 1
            assert len(notes["important_formulas"]) >= 1
            assert notes["advantages_and_disadvantages"] is not None
            assert len(notes["important_technical_terms"]) >= 1
            assert "Important Formulas" in notes["included_sections"]

    def test_study_notes_endpoint_non_educational_video(self, test_client: TestClient, mock_summarizer):
        music_segments = [
            {"text": "Never gonna give you up, never gonna let you down.", "start": 0.0, "duration": 3.0},
            {"text": "Never gonna run around and desert you.", "start": 3.1, "duration": 3.0},
        ]
        with patch("app.main.fetch_transcript", return_value=music_segments), \
             patch("app.main.fetch_video_metadata", return_value={"title": "Official Music Video - Remix", "thumbnail": "https://img.youtube.com/vi/dQw4w9WgXcQ/hqdefault.jpg"}):
            res = test_client.post(
                "/api/study-notes",
                json={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
            )
            assert res.status_code == 200
            data = res.json()
            assert data["is_educational"] is False
            assert data["notes"] is None
            assert "educational" in data["message"].lower()

    def test_study_notes_omits_unsupported_sections(self, mock_summarizer):
        # Educational programming text with NO formulas and NO advantages/disadvantages
        text = (
            "Welcome to this Python programming tutorial on functions. "
            "A function is defined as a reusable block of code triggered when called. "
            "For example, def greet prints a welcome message to the user."
        )
        res = generate_study_notes("abc123def45", "Python Functions Tutorial", text)
        assert res["is_educational"] is True
        notes = res["notes"]
        assert notes["important_formulas"] == []
        assert notes["advantages_and_disadvantages"] is None
        assert "Important Formulas" not in notes["included_sections"]
        assert "Advantages and Disadvantages" not in notes["included_sections"]

    def test_export_notes_docx_produces_valid_word_document(self, test_client: TestClient, mock_summarizer):
        notes_payload = {
            "topic_name": "Linear Algebra Foundations",
            "introduction": "This lecture introduces **Eigenvector** and **Matrix** transformations.",
            "important_concepts": [
                {"heading": "Eigenvectors", "explanation": "Vectors unchanged in direction under transformation."}
            ],
            "definitions": [
                {"term": "Eigenvector", "definition": "An eigenvector is a nonzero vector satisfying A v = lambda v."}
            ],
            "key_points": ["Matrices transform space linearly."],
            "detailed_explanations": [
                {"section_title": "Section 1: Matrix Transformations", "content": "Matrices stretch or rotate vectors."}
            ],
            "examples": ["For example, PCA uses covariance eigenvectors."],
            "important_formulas": [{"formula": "A v = lambda v", "explanation": "Eigenvalue equation."}],
            "advantages_and_disadvantages": {"advantages": ["Simplifies matrix powers."], "disadvantages": []},
            "important_technical_terms": [{"term": "Eigenvalue", "context": "Scalar multiplier lambda."}],
            "summary": "Eigenvectors simplify linear transformations.",
            "important_points_to_remember": ["Solve det(A - lambda I) = 0."],
        }
        docx_bytes = generate_study_notes_docx("aircAruvnKk", "Linear Algebra Foundations", ["Mathematics"], notes_payload)
        assert docx_bytes[:2] == b"PK"

        parsed = Document(io.BytesIO(docx_bytes))
        full_text = "\n".join(p.text for p in parsed.paragraphs)
        assert "Linear Algebra Foundations" in full_text
        assert "Important Formulas" in full_text

        res = test_client.post(
            "/api/export-notes-docx",
            json={
                "video_id": "aircAruvnKk",
                "title": "Linear Algebra Foundations",
                "detected_categories": ["Mathematics"],
                "notes": notes_payload,
            },
        )
        assert res.status_code == 200
        assert "wordprocessingml.document" in res.headers["content-type"]
        assert res.content[:2] == b"PK"

    def test_export_notes_pdf_endpoint(self, test_client: TestClient):
        with patch("app.main.generate_study_notes_pdf", return_value=b"%PDF-1.4\n%%EOF"):
            res = test_client.post(
                "/api/export-notes-pdf",
                json={
                    "video_id": "aircAruvnKk",
                    "title": "Linear Algebra",
                    "detected_categories": ["Mathematics"],
                    "notes": {"topic_name": "Linear Algebra", "introduction": "Intro text."},
                },
            )
            assert res.status_code == 200
            assert res.headers["content-type"] == "application/pdf"
            assert res.content.startswith(b"%PDF")
