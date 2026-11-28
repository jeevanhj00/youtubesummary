"""ROUGE Evaluation Script for Abstractive Summarization.

Compares model-generated summaries against gold reference summaries
using ROUGE-1, ROUGE-2, and ROUGE-L metrics.

Usage:
    python scripts/evaluate_rouge.py [--dataset path/to/dataset.json] [--model MODEL_NAME]
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

# Add backend root to sys.path so app imports work when run as a standalone script
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.schemas import SummaryLength
from app.services.preprocess import clean_transcript
from app.services.summarizer import summarizer_service

# Built-in sample benchmark dataset (used if no external file is provided)
SAMPLE_BENCHMARK = [
    {
        "video_id": "sample_ml_intro",
        "title": "Introduction to Machine Learning and Deep Neural Networks",
        "transcript": [
            {"text": "Welcome to this introductory session on machine learning.", "start": 0.0, "duration": 2.5},
            {"text": "Today we explore how algorithms learn patterns from training data.", "start": 2.6, "duration": 3.0},
            {"text": "Supervised learning uses labeled inputs to predict targets accurately.", "start": 5.8, "duration": 3.5},
            {"text": "Unsupervised learning discovers hidden structures and clusters in unlabeled data.", "start": 9.5, "duration": 4.0},
            {"text": "Deep neural networks stack multiple layers of artificial neurons to process complex features.", "start": 13.8, "duration": 4.5},
            {"text": "Transformer architectures use self-attention to process sequential data in parallel.", "start": 18.5, "duration": 4.0},
            {"text": "In conclusion, these techniques power modern computer vision and natural language processing.", "start": 22.8, "duration": 4.5},
        ],
        "reference_summary": (
            "This video provides an overview of machine learning, focusing on supervised and unsupervised learning. "
            "It explains that deep neural networks process complex features through layered representations. "
            "Transformers utilize self-attention mechanisms to efficiently handle sequential data, "
            "powering contemporary advancements in natural language processing and computer vision."
        ),
    },
    {
        "video_id": "sample_python_basics",
        "title": "Python Performance Optimization Tips",
        "transcript": [
            {"text": "Writing clean Python code is great, but speed also matters.", "start": 0.0, "duration": 2.5},
            {"text": "First, always prefer built-in data structures like dicts and sets for fast lookups.", "start": 2.6, "duration": 3.5},
            {"text": "List comprehensions run faster than traditional for-loops because they are optimized in C.", "start": 6.3, "duration": 4.0},
            {"text": "Avoid unnecessary global variable lookups by binding them to local scopes inside functions.", "start": 10.5, "duration": 4.0},
            {"text": "For heavy numerical operations, leverage NumPy arrays rather than native Python lists.", "start": 14.8, "duration": 4.0},
            {"text": "Finally, profile your application with cProfile to identify actual bottlenecks before optimizing.", "start": 19.0, "duration": 4.0},
        ],
        "reference_summary": (
            "To optimize Python performance, developers should use built-in sets and dictionaries for fast lookups. "
            "List comprehensions and local variable caching improve execution speed. "
            "Numerical tasks should utilize NumPy arrays, and profiling with cProfile helps identify actual performance bottlenecks."
        ),
    },
]


def compute_rouge_fallback(candidate: str, reference: str) -> Dict[str, Dict[str, float]]:
    """Pure-python fallback ROUGE computation if rouge-score package is unavailable."""
    def get_ngrams(tokens: List[str], n: int) -> Dict[Tuple[str, ...], int]:
        ngrams: Dict[Tuple[str, ...], int] = {}
        for i in range(len(tokens) - n + 1):
            gram = tuple(tokens[i : i + n])
            ngrams[gram] = ngrams.get(gram, 0) + 1
        return ngrams

    def calc_rouge_n(cand_tokens: List[str], ref_tokens: List[str], n: int) -> Dict[str, float]:
        cand_ngrams = get_ngrams(cand_tokens, n)
        ref_ngrams = get_ngrams(ref_tokens, n)
        overlap = 0
        for gram, count in cand_ngrams.items():
            if gram in ref_ngrams:
                overlap += min(count, ref_ngrams[gram])

        total_cand = sum(cand_ngrams.values())
        total_ref = sum(ref_ngrams.values())

        p = overlap / max(1, total_cand)
        r = overlap / max(1, total_ref)
        f = (2 * p * r) / max(1e-8, (p + r))
        return {"precision": round(p, 4), "recall": round(r, 4), "fmeasure": round(f, 4)}

    # LCS for ROUGE-L
    def lcs_length(x: List[str], y: List[str]) -> int:
        m, n = len(x), len(y)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m):
            for j in range(n):
                if x[i] == y[j]:
                    dp[i + 1][j + 1] = dp[i][j] + 1
                else:
                    dp[i + 1][j + 1] = max(dp[i + 1][j], dp[i][j + 1])
        return dp[m][n]

    cand_tok = candidate.lower().split()
    ref_tok = reference.lower().split()

    rouge_1 = calc_rouge_n(cand_tok, ref_tok, 1)
    rouge_2 = calc_rouge_n(cand_tok, ref_tok, 2)

    lcs_val = lcs_length(cand_tok, ref_tok)
    p_l = lcs_val / max(1, len(cand_tok))
    r_l = lcs_val / max(1, len(ref_tok))
    f_l = (2 * p_l * r_l) / max(1e-8, (p_l + r_l))
    rouge_l = {"precision": round(p_l, 4), "recall": round(r_l, 4), "fmeasure": round(f_l, 4)}

    return {"rouge1": rouge_1, "rouge2": rouge_2, "rougeL": rouge_l}


def calculate_rouge_scores(candidate: str, reference: str) -> Dict[str, Dict[str, float]]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L using rouge-score library with fallback."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, candidate)
        return {
            "rouge1": {
                "precision": round(scores["rouge1"].precision, 4),
                "recall": round(scores["rouge1"].recall, 4),
                "fmeasure": round(scores["rouge1"].fmeasure, 4),
            },
            "rouge2": {
                "precision": round(scores["rouge2"].precision, 4),
                "recall": round(scores["rouge2"].recall, 4),
                "fmeasure": round(scores["rouge2"].fmeasure, 4),
            },
            "rougeL": {
                "precision": round(scores["rougeL"].precision, 4),
                "recall": round(scores["rougeL"].recall, 4),
                "fmeasure": round(scores["rougeL"].fmeasure, 4),
            },
        }
    except ImportError:
        return compute_rouge_fallback(candidate, reference)


def run_evaluation(dataset_path: str = None):
    """Run ROUGE evaluation across the dataset and display results table."""
    if dataset_path and os.path.exists(dataset_path):
        print(f"[*] Loading evaluation dataset from: {dataset_path}")
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)
    else:
        print("[*] Using built-in sample benchmark dataset (2 items)")
        dataset = SAMPLE_BENCHMARK

    # Ensure model is initialized
    print(f"[*] Initializing model: {summarizer_service.model_name} on {summarizer_service.device}...")
    summarizer_service.load_model()

    total_r1, total_r2, total_rl = 0.0, 0.0, 0.0
    results = []

    print("\n" + "=" * 80)
    print("ROUGE EVALUATION BENCHMARK")
    print("=" * 80)

    for idx, item in enumerate(dataset):
        video_id = item.get("video_id", f"sample_{idx+1}")
        title = item.get("title", "Untitled")
        raw_transcript = item.get("transcript", [])
        reference = item.get("reference_summary", "")

        # Clean transcript
        if isinstance(raw_transcript, list):
            cleaned = clean_transcript(raw_transcript)
        else:
            cleaned = str(raw_transcript)

        # Generate summary
        print(f"\n[{idx+1}/{len(dataset)}] Evaluating: '{title}' ({video_id})...")
        generated_summary, _ = summarizer_service.summarize_transcript(
            cleaned,
            length_option=SummaryLength.MEDIUM,
        )

        scores = calculate_rouge_scores(generated_summary, reference)
        r1_f = scores["rouge1"]["fmeasure"]
        r2_f = scores["rouge2"]["fmeasure"]
        rl_f = scores["rougeL"]["fmeasure"]

        total_r1 += r1_f
        total_r2 += r2_f
        total_rl += rl_f

        results.append({
            "video_id": video_id,
            "title": title,
            "r1": scores["rouge1"],
            "r2": scores["rouge2"],
            "rl": scores["rougeL"],
            "generated": generated_summary,
            "reference": reference,
        })

        print(f"   -> ROUGE-1 F1: {r1_f:.4f} | ROUGE-2 F1: {r2_f:.4f} | ROUGE-L F1: {rl_f:.4f}")

    num_samples = len(dataset)
    avg_r1 = total_r1 / max(1, num_samples)
    avg_r2 = total_r2 / max(1, num_samples)
    avg_rl = total_rl / max(1, num_samples)

    print("\n" + "=" * 80)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 80)
    print(f"Evaluated Samples: {num_samples}")
    print(f"Average ROUGE-1 F1: {avg_r1:.4f}")
    print(f"Average ROUGE-2 F1: {avg_r2:.4f}")
    print(f"Average ROUGE-L F1: {avg_rl:.4f}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate abstractive summaries with ROUGE metrics.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to JSON evaluation benchmark dataset")
    parser.add_argument("--model", type=str, default=None, help="Hugging Face model override")
    args = parser.parse_args()

    if args.model:
        summarizer_service.model_name = args.model

    run_evaluation(args.dataset)
