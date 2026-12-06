"""
Relevance gate threshold calibration utility for ResearchLens AI (Defect D4).
Runs hybrid retrieval on a set of labelled answerable and unanswerable questions
against the active SQLite collection, prints score distributions for cross-encoder
rerank logits and dense cosine similarity scores, and suggests empirical thresholds
for MIN_RERANK_SCORE and MIN_DENSE_SCORE without inventing numbers.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.db_manager import DatabaseManager  # noqa: E402
from modules.hybrid_search import hybrid_search  # noqa: E402


def _summarize(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None, "mean": None}
    s = sorted(values)
    n = len(s)
    return {
        "n": n,
        "min": round(s[0], 4),
        "p25": round(s[max(0, int(0.25 * (n - 1)))], 4),
        "median": round(statistics.median(s), 4),
        "p75": round(s[min(n - 1, int(0.75 * (n - 1)))], 4),
        "max": round(s[-1], 4),
        "mean": round(statistics.mean(s), 4),
    }


def calibrate_thresholds(
    questions_path: str,
    collection_id: Optional[str] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Measures score distributions over answerable vs unanswerable calibration questions."""
    if not os.path.exists(questions_path):
        raise FileNotFoundError(
            f"Calibration file not found at {questions_path}. "
            "Create a JSON list with at least 10 answerable and 10 unanswerable questions "
            "(each with 'question' and 'answerable': true/false)."
        )

    with open(questions_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    db = DatabaseManager()
    if collection_id is None:
        cols = db.list_collections()
        if not cols:
            raise ValueError("No collections in database.")
        collection_id = cols[0]["id"]

    ans_rerank: List[float] = []
    ans_dense: List[float] = []
    unans_rerank: List[float] = []
    unans_dense: List[float] = []
    per_question: List[Dict[str, Any]] = []

    for item in items:
        q = item.get("question", "").strip()
        if not q or q.startswith("TODO"):
            continue
        is_ans = bool(item.get("answerable", True))
        hits = hybrid_search(query=q, collection_id=collection_id, top_k=top_k, db=db)

        best_rerank = max((h.rerank_score for h in hits if h.rerank_score is not None), default=None)
        best_dense = max((h.dense_score for h in hits if h.dense_score is not None), default=None)

        per_question.append({
            "question": q,
            "answerable": is_ans,
            "best_rerank": best_rerank,
            "best_dense": best_dense,
        })

        if is_ans:
            if best_rerank is not None:
                ans_rerank.append(best_rerank)
            if best_dense is not None:
                ans_dense.append(best_dense)
        else:
            if best_rerank is not None:
                unans_rerank.append(best_rerank)
            if best_dense is not None:
                unans_dense.append(best_dense)

    if len(ans_rerank) < 10 or len(unans_rerank) < 10:
        print(
            f"WARNING: Insufficient calibration questions evaluated "
            f"(answerable={len(ans_rerank)}, unanswerable={len(unans_rerank)}; "
            f"recommended >= 10 of each). Cannot recommend reliable final thresholds."
        )

    ans_r_sum = _summarize(ans_rerank)
    unans_r_sum = _summarize(unans_rerank)
    ans_d_sum = _summarize(ans_dense)
    unans_d_sum = _summarize(unans_dense)

    suggested_rerank = None
    if ans_r_sum["min"] is not None and unans_r_sum["max"] is not None:
        suggested_rerank = round((ans_r_sum["p25"] + unans_r_sum["p75"]) / 2.0, 4)

    suggested_dense = None
    if ans_d_sum["min"] is not None and unans_d_sum["max"] is not None:
        suggested_dense = round((ans_d_sum["p25"] + unans_d_sum["p75"]) / 2.0, 4)

    result = {
        "collection_id": collection_id,
        "answerable_rerank": ans_r_sum,
        "unanswerable_rerank": unans_r_sum,
        "answerable_dense": ans_d_sum,
        "unanswerable_dense": unans_d_sum,
        "suggested_min_rerank_score": suggested_rerank,
        "suggested_min_dense_score": suggested_dense,
        "per_question": per_question,
    }

    print("\n=== Gate Calibration Score Distributions ===")
    print("Answerable   rerank:", ans_r_sum)
    print("Unanswerable rerank:", unans_r_sum)
    print("Answerable   dense :", ans_d_sum)
    print("Unanswerable dense :", unans_d_sum)
    print(f"Suggested MIN_RERANK_SCORE: {suggested_rerank}")
    print(f"Suggested MIN_DENSE_SCORE : {suggested_dense}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate RAG relevance gate thresholds.")
    parser.add_argument(
        "--questions",
        default="evaluation/testset/calibration_questions.json",
        help="Path to JSON file with answerable & unanswerable questions.",
    )
    parser.add_argument("--collection-id", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    calibrate_thresholds(args.questions, collection_id=args.collection_id, top_k=args.top_k)
