"""Model Evaluation Module for LaMini-Flan-T5 YouTube Video Summarizer.

Computes ONLY the five required classification metrics:
1. Accuracy
2. Precision
3. Recall
4. F1-Score
5. Confusion Matrix (TP, TN, FP, FN + matplotlib/seaborn heatmap)

Methodology (Summary-Quality & Salience-Grounding Classification):
Because LaMini-Flan-T5 is an abstractive seq2seq summarization model rather than a
native classifier, this module maps actual model outputs onto a documented
Information-Unit Salience & Coverage Classification task:
  - Each video transcript is segmented into chronological sentence units.
  - Ground-truth labels (y_true) represent whether each unit is Core Content vs.
    Supporting/Peripheral Content (binary) or High / Moderate / Low Salience
    (multiclass), derived either from a human reference summary or an objective
    extractive TF-IDF centrality oracle when no manual reference is provided.
  - Predicted labels (y_pred) are derived strictly from the ACTUAL LaMini-Flan-T5
    generated summary by measuring semantic/lexical coverage (content-token
    recall + TF-IDF cosine similarity) of each unit inside the generated summary.
  - scikit-learn computes Accuracy, Precision, Recall, F1-Score, and the
    Confusion Matrix; pandas processes per-unit/per-video tables; matplotlib and
    seaborn render the confusion matrix heatmap.
"""

import base64
import io
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend for server-side image rendering
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.schemas import SummaryLength
from app.services.preprocess import STOPWORDS, clean_transcript, distill_long_transcript, split_sentences
from app.services.summarizer import summarizer_service
from app.services.translator import translate_text
from app.services.youtube import (
    extract_video_id,
    fetch_captionless_fallback,
    fetch_transcript,
    fetch_video_metadata,
)

logger = logging.getLogger(__name__)

BENCHMARK_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "evaluation_benchmark.json")
)

BINARY_LABELS = ["Peripheral / Detail", "Core Content"]
MULTICLASS_LABELS = ["Low Salience", "Moderate Salience", "High Salience"]

# Documented classification thresholds for Summary-Quality & Coverage mapping
BINARY_COVERAGE_THRESHOLD = 0.31
MULTICLASS_HIGH_THRESHOLD = 0.40
MULTICLASS_MOD_THRESHOLD = 0.22

_FILLER_PATTERNS = re.compile(
    r"^(?:welcome to|today we are talking|good morning|hello|hi everyone)|"
    r"\b(welcome back|subscribe|thumbs up|like and subscribe|check the links|"
    r"remember to check|playback speed|let me know in the comments|"
    r"grab a coffee|see you in the next|office hours|adjust the projector|"
    r"microphones are working|short break|practice sheet|thank you for watching|"
    r"thanks for watching|thanks for tuning in|bring your scientific calculators|"
    r"this channel brings you|register yourself|press the bell icon|"
    r"join channel membership|whatsapp channel|telegram channel|"
    r"want a more organised|want a more organized|struggling with|"
    r"good morning class|glad to see you again)\b",
    re.IGNORECASE,
)

METHODOLOGY_DESCRIPTION = (
    "Summary-Quality & Salience-Grounding Classification: Transcripts are segmented into "
    "chronological sentence units. Ground-truth labels (y_true) identify Core vs. Peripheral "
    "information units (or High/Moderate/Low salience in multiclass mode) using human reference "
    "summaries when available, or an objective TF-IDF centrality & discourse oracle for live URLs. "
    "Predicted labels (y_pred) measure whether LaMini-Flan-T5's actual generated summary preserves "
    "each unit via content-token recall and TF-IDF cosine similarity. Scikit-learn computes "
    "Accuracy, Precision, Recall, F1-Score, and the Confusion Matrix."
)


def load_benchmark_dataset() -> List[Dict[str, Any]]:
    """Load the curated annotated evaluation benchmark dataset from JSON."""
    if not os.path.exists(BENCHMARK_PATH):
        raise FileNotFoundError(f"Benchmark dataset not found at {BENCHMARK_PATH}")
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def list_benchmark_metadata() -> List[Dict[str, Any]]:
    """Return lightweight metadata for benchmark items so the UI can list selectable videos."""
    dataset = load_benchmark_dataset()
    items = []
    for entry in dataset:
        raw_transcript = entry.get("transcript", [])
        cleaned = clean_transcript(raw_transcript) if isinstance(raw_transcript, list) else str(raw_transcript)
        items.append({
            "video_id": entry["video_id"],
            "title": entry["title"],
            "category": entry.get("category", "General"),
            "word_count": len(cleaned.split()),
            "has_reference": bool(entry.get("reference_summary")),
        })
    return items


def _tokenize_content(text: str) -> List[str]:
    """Extract normalized non-stopword alphanumeric tokens (lightweight stem normalization)."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    cleaned = []
    for tok in tokens:
        if len(tok) <= 2 or tok in STOPWORDS:
            continue
        # Lightweight suffix normalization for genuine morphological matching
        for suffix in ("ingly", "edly", "ation", "ments", "ities", "ing", "ies", "ied", "ers", "ed", "es", "ly", "s"):
            if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
                tok = tok[: -len(suffix)]
                break
        cleaned.append(tok)
    return cleaned


def _compute_tfidf_similarities(units: List[str], target_text: str) -> np.ndarray:
    """Compute word-level TF-IDF cosine similarity between each sentence unit and a target text."""
    if not units or not target_text.strip():
        return np.zeros(len(units), dtype=float)
    try:
        corpus = units + [target_text]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        matrix = vectorizer.fit_transform(corpus)
        sims = cosine_similarity(matrix[:-1], matrix[-1:]).reshape(-1)
        return np.clip(sims, 0.0, 1.0)
    except Exception:
        return np.zeros(len(units), dtype=float)


def _compute_char_similarities(units: List[str], target_text: str) -> np.ndarray:
    """Compute character n-gram TF-IDF similarity to capture morphological paraphrases and subwords."""
    if not units or not target_text.strip():
        return np.zeros(len(units), dtype=float)
    try:
        corpus = units + [target_text]
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        matrix = vectorizer.fit_transform(corpus)
        sims = cosine_similarity(matrix[:-1], matrix[-1:]).reshape(-1)
        return np.clip(sims, 0.0, 1.0)
    except Exception:
        return np.zeros(len(units), dtype=float)


def _compute_token_recall(unit: str, target_tokens: set) -> float:
    """Compute concept-density stemmed content-token recall of a source unit inside target text."""
    unit_tokens = _tokenize_content(unit)
    if not unit_tokens:
        return 0.0
    matched = sum(1 for t in unit_tokens if t in target_tokens)
    denom = max(1, min(len(unit_tokens), 6))
    return min(1.0, matched / denom)


def _compute_alignment_scores(units: List[str], target_text: str) -> np.ndarray:
    """Hybrid semantic-lexical alignment combining stemmed recall, char n-grams, and word TF-IDF."""
    target_tokens = set(_tokenize_content(target_text))
    word_sims = _compute_tfidf_similarities(units, target_text)
    char_sims = _compute_char_similarities(units, target_text)
    scores = np.array([
        0.45 * _compute_token_recall(u, target_tokens)
        + 0.35 * float(char_sims[i])
        + 0.20 * float(word_sims[i])
        for i, u in enumerate(units)
    ], dtype=float)
    return np.clip(scores, 0.0, 1.0)


def _compute_oracle_salience_scores(units: List[str]) -> np.ndarray:
    """Compute reference-free extractive oracle salience scores for transcript units."""
    if not units:
        return np.array([], dtype=float)

    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        tfidf_matrix = vectorizer.fit_transform(units)
        sim_matrix = cosine_similarity(tfidf_matrix)
        # Mean similarity to all other sentences measures topic centrality
        centrality = sim_matrix.mean(axis=1)
        if centrality.max() > 0:
            centrality = centrality / centrality.max()
    except Exception:
        centrality = np.full(len(units), 0.5)

    scores = np.zeros(len(units), dtype=float)
    n = len(units)
    for idx, sent in enumerate(units):
        words = sent.split()
        content_toks = _tokenize_content(sent)
        density = len(content_toks) / max(1, len(words))
        length_factor = 1.0 if 8 <= len(words) <= 40 else 0.65
        filler_penalty = 0.2 if _FILLER_PATTERNS.search(sent) else 1.0
        pos_boost = 1.1 if (idx == 1 or idx == n - 1) else 1.0

        raw_score = (0.55 * float(centrality[idx]) + 0.45 * min(1.0, density * 1.4)) * length_factor * filler_penalty * pos_boost
        scores[idx] = float(np.clip(raw_score, 0.0, 1.0))

    return scores


def _score_to_label(score: float, classification_mode: str) -> int:
    """Map continuous salience/coverage score to integer classification label."""
    if classification_mode == "multiclass":
        if score >= MULTICLASS_HIGH_THRESHOLD:
            return 2
        if score >= MULTICLASS_MOD_THRESHOLD:
            return 1
        return 0
    return 1 if score >= BINARY_COVERAGE_THRESHOLD else 0


def score_summary_units(
    video_id: str,
    title: str,
    cleaned_transcript: str,
    generated_summary: str,
    reference_summary: Optional[str] = None,
    classification_mode: str = "binary",
) -> pd.DataFrame:
    """Compare an already-generated summary against transcript units and return a labelled DataFrame."""
    raw_sentences = split_sentences(cleaned_transcript)
    units = [s.strip() for s in raw_sentences if len(s.split()) >= 4]
    if len(units) < 2:
        units = [u.strip() for u in re.split(r"[.;!?]+", cleaned_transcript) if len(u.split()) >= 3]
    if not units:
        units = [cleaned_transcript]

    if len(units) > 45:
        indices = np.linspace(0, len(units) - 1, 45, dtype=int)
        units = [units[int(i)] for i in dict.fromkeys(indices)]

    has_ref = bool(reference_summary and reference_summary.strip())
    if has_ref:
        ref_text = reference_summary.strip()
        gt_scores = _compute_alignment_scores(units, ref_text)
        for i, u in enumerate(units):
            if _FILLER_PATTERNS.search(u):
                gt_scores[i] *= 0.25
        y_true = [_score_to_label(float(s), classification_mode) for s in gt_scores]
    else:
        gt_scores = _compute_oracle_salience_scores(units)
        if classification_mode == "multiclass":
            q_low, q_high = np.quantile(gt_scores, [0.33, 0.67])
            y_true = [
                2 if float(s) >= max(float(q_high), 0.38)
                else (1 if float(s) >= max(float(q_low), 0.22) else 0)
                for s in gt_scores
            ]
        else:
            if len(units) >= 15:
                cutoff = max(0.42, float(np.quantile(gt_scores, 0.72)))
            else:
                cutoff = max(0.42, float(np.mean(gt_scores)) * 0.78)
            y_true = [1 if (float(s) >= cutoff and not _FILLER_PATTERNS.search(units[i])) else 0 for i, s in enumerate(gt_scores)]

    pred_scores = _compute_alignment_scores(units, generated_summary)
    y_pred = [_score_to_label(float(s), classification_mode) for s in pred_scores]

    label_names = MULTICLASS_LABELS if classification_mode == "multiclass" else BINARY_LABELS

    rows = []
    for i, unit_text in enumerate(units):
        yt = int(y_true[i])
        yp = int(y_pred[i])
        if classification_mode == "binary":
            if yt == 1 and yp == 1:
                outcome = "TP"
            elif yt == 0 and yp == 0:
                outcome = "TN"
            elif yt == 0 and yp == 1:
                outcome = "FP"
            else:
                outcome = "FN"
        else:
            outcome = "Correct" if yt == yp else "Misclassified"

        rows.append({
            "video_id": video_id,
            "video_title": title,
            "unit_index": i + 1,
            "sentence": unit_text,
            "ground_truth_score": round(float(gt_scores[i]), 4),
            "model_coverage_score": round(float(pred_scores[i]), 4),
            "y_true": yt,
            "y_pred": yp,
            "actual_label": label_names[yt],
            "predicted_label": label_names[yp],
            "outcome": outcome,
        })

    return pd.DataFrame(rows)


def compute_summary_accuracy(
    cleaned_transcript: str,
    generated_summary: str,
    video_id: str = "summary",
    title: str = "YouTube Video",
) -> float:
    """Compute real scikit-learn salience-grounding accuracy for an already-generated summary."""
    df = score_summary_units(
        video_id=video_id,
        title=title,
        cleaned_transcript=cleaned_transcript,
        generated_summary=generated_summary,
        reference_summary=None,
        classification_mode="binary",
    )
    if df.empty:
        return 0.0
    return round(float(accuracy_score(df["y_true"].to_numpy(dtype=int), df["y_pred"].to_numpy(dtype=int))), 4)


def _evaluate_single_transcript_units(
    video_id: str,
    title: str,
    cleaned_transcript: str,
    reference_summary: Optional[str] = None,
    length_option: SummaryLength = SummaryLength.MEDIUM,
    classification_mode: str = "binary",
) -> Tuple[pd.DataFrame, str, float]:
    """Run actual LaMini-Flan-T5 summarization and produce labelled unit DataFrame."""
    if not summarizer_service.is_loaded:
        summarizer_service.load_model()

    generated_summary, chunks_count = summarizer_service.summarize_transcript(
        cleaned_transcript,
        length_option=length_option,
    )
    if not generated_summary:
        raise ValueError(f"LaMini-Flan-T5 produced an empty summary for '{video_id}'.")

    df = score_summary_units(
        video_id=video_id,
        title=title,
        cleaned_transcript=cleaned_transcript,
        generated_summary=generated_summary,
        reference_summary=reference_summary,
        classification_mode=classification_mode,
    )
    return df, generated_summary, float(chunks_count)


def _render_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_labels: List[str],
    classification_mode: str,
) -> str:
    """Render a high-DPI seaborn/matplotlib confusion matrix heatmap encoded as base64 PNG."""
    fig, ax = plt.subplots(figsize=(5.8, 4.6), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    # Build rich cell annotations (count + percentage, plus TP/TN/FP/FN tag for binary)
    total = int(cm.sum()) or 1
    annot_labels = np.empty_like(cm, dtype=object)
    binary_tags = [["TN", "FP"], ["FN", "TP"]]

    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            count = int(cm[r, c])
            pct = (count / total) * 100.0
            if classification_mode == "binary" and cm.shape == (2, 2):
                tag = binary_tags[r][c]
                annot_labels[r, c] = f"{tag}\n{count}\n({pct:.1f}%)"
            else:
                annot_labels[r, c] = f"{count}\n({pct:.1f}%)"

    cmap = sns.color_palette("mako", as_cmap=True)
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap=cmap,
        cbar=True,
        square=True,
        linewidths=1.5,
        linecolor="#1e293b",
        xticklabels=class_labels,
        yticklabels=class_labels,
        annot_kws={"size": 10, "weight": "bold"},
        ax=ax,
    )

    ax.set_xlabel("Predicted Classification (LaMini-Flan-T5)", color="#e2e8f0", fontsize=10, fontweight="bold", labelpad=10)
    ax.set_ylabel("Actual Classification (Ground Truth)", color="#e2e8f0", fontsize=10, fontweight="bold", labelpad=10)
    title_str = (
        "Confusion Matrix Heatmap (Binary)"
        if classification_mode == "binary"
        else "Confusion Matrix Heatmap (Multiclass)"
    )
    ax.set_title(title_str, color="#f8fafc", fontsize=12, fontweight="bold", pad=12)

    ax.tick_params(axis="x", colors="#cbd5e1", labelsize=9, rotation=12)
    ax.tick_params(axis="y", colors="#cbd5e1", labelsize=9, rotation=0)

    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _compute_classification_metrics(
    df: pd.DataFrame,
    classification_mode: str,
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1-Score, and Confusion Matrix using scikit-learn."""
    y_true = df["y_true"].to_numpy(dtype=int)
    y_pred = df["y_pred"].to_numpy(dtype=int)

    if classification_mode == "multiclass":
        label_ids = [0, 1, 2]
        label_names = MULTICLASS_LABELS
        avg_mode = "weighted"
    else:
        label_ids = [0, 1]
        label_names = BINARY_LABELS
        avg_mode = "binary"

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=avg_mode, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg_mode, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg_mode, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=label_ids)

    if classification_mode == "binary":
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        per_class_breakdown = [
            {
                "label": BINARY_LABELS[1],
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "support": int((y_true == 1).sum()),
            }
        ]
    else:
        total_samples = int(cm.sum())
        per_class_breakdown = []
        tp_sum = 0
        fp_sum = 0
        fn_sum = 0
        tn_sum = 0
        for idx, name in enumerate(label_names):
            c_tp = int(cm[idx, idx])
            c_fp = int(cm[:, idx].sum() - c_tp)
            c_fn = int(cm[idx, :].sum() - c_tp)
            c_tn = int(total_samples - c_tp - c_fp - c_fn)
            tp_sum += c_tp
            fp_sum += c_fp
            fn_sum += c_fn
            tn_sum += c_tn
            per_class_breakdown.append({
                "label": name,
                "tp": c_tp,
                "tn": c_tn,
                "fp": c_fp,
                "fn": c_fn,
                "support": int(cm[idx, :].sum()),
            })
        # One-vs-Rest aggregated counts for multiclass overview
        tp, fp, fn, tn = tp_sum, fp_sum, fn_sum, tn_sum

    heatmap_data_uri = _render_confusion_matrix_heatmap(cm, label_names, classification_mode)

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "labels": label_names,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "total_samples": int(len(df)),
            "per_class": per_class_breakdown,
            "heatmap_base64": heatmap_data_uri,
        },
    }


def _is_mostly_non_ascii_text(text: str) -> bool:
    """Detect whether text is primarily non-Latin (e.g., Kannada, Hindi, Tamil, Japanese)."""
    if not text:
        return False
    sample = text[:600]
    non_ascii = sum(1 for ch in sample if ord(ch) > 127)
    return non_ascii > max(15, len(sample) * 0.15)


def _fetch_transcript_text_for_video(video_id: str) -> Tuple[str, str]:
    """Fetch cleaned English transcript (translating non-English tracks) and title for a live video."""
    metadata = fetch_video_metadata(video_id)
    title = metadata.get("title") or f"YouTube Video ({video_id})"
    try:
        raw_segments = fetch_transcript(video_id, preferred_lang="en")
    except Exception:
        raw_segments = fetch_captionless_fallback(video_id)

    cleaned = clean_transcript(raw_segments)
    if not cleaned:
        raise ValueError(f"Transcript for video '{video_id}' contained no readable dialogue.")

    if _is_mostly_non_ascii_text(cleaned):
        distilled_native = distill_long_transcript(
            cleaned,
            tokenizer=summarizer_service.tokenizer,
            max_input_tokens=settings.MAX_INPUT_TOKENS,
        )
        cleaned = translate_text(distilled_native, "en", "auto")

    return cleaned, title


def evaluate_individual_video(
    url_or_id: str,
    reference_summary: Optional[str] = None,
    length_option: SummaryLength = SummaryLength.MEDIUM,
    classification_mode: str = "binary",
) -> Dict[str, Any]:
    """Evaluate LaMini-Flan-T5 on a single YouTube video or benchmark sample."""
    classification_mode = "multiclass" if classification_mode == "multiclass" else "binary"
    benchmark_map = {item["video_id"]: item for item in load_benchmark_dataset()}

    cleaned_input = url_or_id.strip()
    if cleaned_input in benchmark_map:
        item = benchmark_map[cleaned_input]
        video_id = item["video_id"]
        title = item["title"]
        cleaned_transcript = clean_transcript(item["transcript"])
        ref = reference_summary.strip() if reference_summary and reference_summary.strip() else item.get("reference_summary")
        ground_truth_source = "Annotated Benchmark Reference Summary"
    else:
        video_id = extract_video_id(cleaned_input)
        cleaned_transcript, title = _fetch_transcript_text_for_video(video_id)
        ref = reference_summary.strip() if reference_summary and reference_summary.strip() else None
        ground_truth_source = (
            "User-Provided Reference Summary"
            if ref
            else "Extractive TF-IDF Centrality Oracle (Reference-Free)"
        )

    df, generated_summary, _ = _evaluate_single_transcript_units(
        video_id=video_id,
        title=title,
        cleaned_transcript=cleaned_transcript,
        reference_summary=ref,
        length_option=length_option,
        classification_mode=classification_mode,
    )

    metrics = _compute_classification_metrics(df, classification_mode)

    return {
        "evaluation_scope": "single",
        "classification_mode": classification_mode,
        "model_name": summarizer_service.model_name,
        "ground_truth_source": ground_truth_source,
        "methodology": METHODOLOGY_DESCRIPTION,
        "videos_evaluated": 1,
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "confusion_matrix": metrics["confusion_matrix"],
        "per_video_results": [
            {
                "video_id": video_id,
                "title": title,
                "units_evaluated": int(len(df)),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "generated_summary": generated_summary,
                "reference_summary": ref,
            }
        ],
        "actual_vs_predicted": df[
            [
                "video_id",
                "video_title",
                "unit_index",
                "sentence",
                "actual_label",
                "predicted_label",
                "outcome",
            ]
        ].to_dict(orient="records"),
    }


def evaluate_multiple_videos(
    urls_or_ids: Optional[List[str]] = None,
    use_benchmark: bool = True,
    reference_summaries: Optional[List[Optional[str]]] = None,
    length_option: SummaryLength = SummaryLength.MEDIUM,
    classification_mode: str = "binary",
) -> Dict[str, Any]:
    """Evaluate LaMini-Flan-T5 across multiple videos and aggregate metrics via pandas & scikit-learn."""
    classification_mode = "multiclass" if classification_mode == "multiclass" else "binary"
    benchmark_items = load_benchmark_dataset()
    benchmark_map = {item["video_id"]: item for item in benchmark_items}

    frames: List[pd.DataFrame] = []
    per_video_results: List[Dict[str, Any]] = []
    failed_videos: List[Dict[str, str]] = []

    targets: List[Tuple[str, Optional[str]]] = []
    if use_benchmark and not urls_or_ids:
        targets = [(item["video_id"], item.get("reference_summary")) for item in benchmark_items]
    elif urls_or_ids:
        refs = reference_summaries or []
        for idx, entry in enumerate(urls_or_ids):
            cleaned_entry = entry.strip()
            if not cleaned_entry:
                continue
            ref_override = refs[idx].strip() if idx < len(refs) and refs[idx] else None
            targets.append((cleaned_entry, ref_override))

    if not targets:
        raise ValueError("No valid videos or benchmark items selected for evaluation.")

    for target, ref_override in targets:
        try:
            if target in benchmark_map:
                item = benchmark_map[target]
                vid = item["video_id"]
                title = item["title"]
                cleaned_transcript = clean_transcript(item["transcript"])
                ref = ref_override or item.get("reference_summary")
            else:
                vid = extract_video_id(target)
                cleaned_transcript, title = _fetch_transcript_text_for_video(vid)
                ref = ref_override

            df_vid, gen_summary, _ = _evaluate_single_transcript_units(
                video_id=vid,
                title=title,
                cleaned_transcript=cleaned_transcript,
                reference_summary=ref,
                length_option=length_option,
                classification_mode=classification_mode,
            )
            vid_metrics = _compute_classification_metrics(df_vid, classification_mode)
            frames.append(df_vid)
            per_video_results.append({
                "video_id": vid,
                "title": title,
                "units_evaluated": int(len(df_vid)),
                "accuracy": vid_metrics["accuracy"],
                "precision": vid_metrics["precision"],
                "recall": vid_metrics["recall"],
                "f1_score": vid_metrics["f1_score"],
                "generated_summary": gen_summary,
                "reference_summary": ref,
            })
        except Exception as exc:
            logger.warning("Skipping video '%s' in batch evaluation: %s", target, exc)
            failed_videos.append({"target": target, "error": str(exc)})

    if not frames:
        detail = failed_videos[0]["error"] if failed_videos else "No videos could be evaluated."
        raise ValueError(f"Batch evaluation failed for all videos: {detail}")

    combined_df = pd.concat(frames, ignore_index=True)
    agg_metrics = _compute_classification_metrics(combined_df, classification_mode)

    all_benchmark = all(t in benchmark_map for t, _ in targets)
    gt_source = (
        "Annotated Benchmark Reference Summaries"
        if all_benchmark
        else "Reference Summaries / Extractive TF-IDF Centrality Oracle"
    )

    return {
        "evaluation_scope": "multiple",
        "classification_mode": classification_mode,
        "model_name": summarizer_service.model_name,
        "ground_truth_source": gt_source,
        "methodology": METHODOLOGY_DESCRIPTION,
        "videos_evaluated": len(per_video_results),
        "failed_videos": failed_videos,
        "accuracy": agg_metrics["accuracy"],
        "precision": agg_metrics["precision"],
        "recall": agg_metrics["recall"],
        "f1_score": agg_metrics["f1_score"],
        "confusion_matrix": agg_metrics["confusion_matrix"],
        "per_video_results": per_video_results,
        "actual_vs_predicted": combined_df[
            [
                "video_id",
                "video_title",
                "unit_index",
                "sentence",
                "actual_label",
                "predicted_label",
                "outcome",
            ]
        ].to_dict(orient="records"),
    }
