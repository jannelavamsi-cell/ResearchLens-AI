"""
Evaluation harness: Retrieval Ablation Study.
Benchmarks Dense-only (FAISS), BM25-only, Hybrid (RRF), and Hybrid + Cross-Encoder Rerank.
Computes Precision@K, Recall@K, Hit-Rate@K, MRR, and nDCG@K over human (paper, page)
relevance judgments with bootstrap 95% confidence intervals, per-query breakdown, and small-n alerts.
"""

import logging
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from database.db_manager import DatabaseManager
from modules.bm25_search import BM25SearchEngine
from modules.hybrid_search import compute_rrf_scores
from modules.reranking import CrossEncoderReranker
from modules.semantic_search import SemanticSearchEngine

logger = logging.getLogger("researchlens.eval.retrieval")


def compute_dcg(relevances: List[int], k: int) -> float:
    """Computes Discounted Cumulative Gain at rank K."""
    dcg = 0.0
    for i in range(min(k, len(relevances))):
        rel = relevances[i]
        rank = i + 1
        dcg += rel / math.log2(rank + 1)
    return dcg


def compute_ndcg(relevances: List[int], k: int, total_relevant: Optional[int] = None) -> float:
    """Computes Normalized Discounted Cumulative Gain at rank K."""
    actual_dcg = compute_dcg(relevances, k)
    if total_relevant is not None and total_relevant > 0:
        ideal_count = min(k, total_relevant)
        ideal_relevances = [1] * ideal_count + [0] * max(0, k - ideal_count)
    else:
        ideal_relevances = sorted(relevances, reverse=True)
    ideal_dcg = compute_dcg(ideal_relevances, k)
    if ideal_dcg == 0.0:
        return 0.0
    return actual_dcg / ideal_dcg


def is_chunk_relevant(chunk_text: str, relevant_keywords: List[str]) -> bool:
    """Keyword fallback matcher used only for legacy keyword-annotated synthetic fixtures."""
    text_lower = chunk_text.lower()
    matches = sum(1 for kw in relevant_keywords if kw.lower() in text_lower)
    return matches >= 1


def _build_paper_filename_map(collection_id: str, db: DatabaseManager) -> Dict[str, str]:
    papers = db.list_papers(collection_id)
    return {p["id"]: p.get("filename", "") for p in papers}


def _match_relevant_page_judgments(
    hit: Any,
    rel_pages: List[Dict[str, Any]],
    paper_id_to_filename: Dict[str, str],
) -> Optional[Tuple[str, int]]:
    """
    Returns matched (filename, page) key if hit covers one of the annotated human relevance pages,
    else None.
    """
    hit_fname = paper_id_to_filename.get(hit.paper_id, "").lower()
    for jp in rel_pages:
        j_fname = str(jp.get("filename") or jp.get("paper") or "").lower()
        j_page = int(jp.get("page", 0))
        if j_fname and hit_fname and j_fname == hit_fname:
            if hit.page_start <= j_page <= hit.page_end:
                return (j_fname, j_page)
    return None


def bootstrap_ci(
    values: List[float],
    n_boot: int = 500,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Computes non-parametric bootstrap percentile (low, high) confidence interval."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        v = round(values[0], 3)
        return (v, v)

    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int((alpha / 2.0) * (n_boot - 1)))
    hi_idx = min(n_boot - 1, int((1.0 - alpha / 2.0) * (n_boot - 1)))
    return round(means[lo_idx], 3), round(means[hi_idx], 3)


def evaluate_retrieval_ablation(
    queries: List[Dict[str, Any]],
    collection_id: str,
    db: DatabaseManager,
    k_eval: int = 3,
    include_details: bool = False,
    index_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs multi-stage ablation comparing Dense-only, BM25-only, Hybrid (RRF), and Hybrid + Rerank.
    Uses human (filename, page) judgments when present, with Hit-Rate@K, per-query metrics,
    95% bootstrap confidence intervals, and small-sample warnings.
    """
    semantic_engine = SemanticSearchEngine(index_dir=index_dir)
    bm25_engine = BM25SearchEngine()
    reranker = CrossEncoderReranker()
    pid_to_fname = _build_paper_filename_map(collection_id, db)

    # Ensure both engines index chunks from the supplied db if not already built
    all_db_chunks = db.get_all_chunks(collection_id)
    if all_db_chunks:
        bm25_engine.index_chunks(collection_id, all_db_chunks)
        if index_dir is not None and not (semantic_engine._index_path(collection_id)).exists():
            semantic_engine.rebuild_index(collection_id, all_db_chunks)

    modes = ["Dense Only", "BM25 Only", "Hybrid (RRF)", "Hybrid + Reranker"]
    metrics: Dict[str, Dict[str, List[float]]] = {
        m: {"p_at_k": [], "r_at_k": [], "hit_rate": [], "mrr": [], "ndcg": []} for m in modes
    }
    per_query_rows: List[Dict[str, Any]] = []

    for item in queries:
        query = item["query"]
        rel_pages = item.get("relevant_pages", [])
        target_keywords = item.get("relevant_keywords", [])
        has_page_judgments = isinstance(rel_pages, list) and len(rel_pages) > 0

        dense_hits = semantic_engine.search(collection_id=collection_id, query=query, top_k=10)
        bm25_hits = bm25_engine.search(collection_id=collection_id, query=query, top_k=10)
        rrf_hits = compute_rrf_scores([dense_hits, bm25_hits], k=60)
        reranked_hits = reranker.rerank(query, rrf_hits[:10], top_k=10) if rrf_hits else []

        eval_sets = {
            "Dense Only": dense_hits[:k_eval],
            "BM25 Only": bm25_hits[:k_eval],
            "Hybrid (RRF)": rrf_hits[:k_eval],
            "Hybrid + Reranker": reranked_hits[:k_eval],
        }

        for mode, hits in eval_sets.items():
            matched_gold_pages: Set[Tuple[str, int]] = set()
            relevances: List[int] = []

            if has_page_judgments:
                for h in hits:
                    matched_key = _match_relevant_page_judgments(h, rel_pages, pid_to_fname)
                    if matched_key is not None:
                        relevances.append(1)
                        matched_gold_pages.add(matched_key)
                    else:
                        relevances.append(0)
                total_rel = len({(str(jp.get("filename") or jp.get("paper") or "").lower(), int(jp.get("page", 0))) for jp in rel_pages})
                r_k = len(matched_gold_pages) / max(1, total_rel)
            else:
                relevances = [1 if is_chunk_relevant(h.text, target_keywords) else 0 for h in hits]
                total_rel = max(1, sum(relevances)) if sum(relevances) > 0 else None
                r_k = 1.0 if sum(relevances) > 0 else 0.0

            p_k = sum(relevances) / max(1, k_eval)
            hit_rate = 1.0 if sum(relevances) > 0 else 0.0

            mrr = 0.0
            for rank_0, rel in enumerate(relevances):
                if rel == 1:
                    mrr = 1.0 / (rank_0 + 1)
                    break

            ndcg_val = compute_ndcg(relevances, k_eval, total_relevant=total_rel)

            metrics[mode]["p_at_k"].append(p_k)
            metrics[mode]["r_at_k"].append(r_k)
            metrics[mode]["hit_rate"].append(hit_rate)
            metrics[mode]["mrr"].append(mrr)
            metrics[mode]["ndcg"].append(ndcg_val)

            per_query_rows.append(
                {
                    "query": query,
                    "mode": mode,
                    f"Precision@{k_eval}": round(p_k, 3),
                    f"Recall@{k_eval}": round(r_k, 3),
                    f"Hit-Rate@{k_eval}": round(hit_rate, 3),
                    "MRR": round(mrr, 3),
                    f"nDCG@{k_eval}": round(ndcg_val, 3),
                    "judgment_type": "page_level" if has_page_judgments else "keyword_fallback",
                }
            )

    summary: Dict[str, Dict[str, Any]] = {}
    for mode, scores in metrics.items():
        summary[mode] = {
            f"Precision@{k_eval}": round(sum(scores["p_at_k"]) / max(1, len(scores["p_at_k"])), 3),
            f"Recall@{k_eval}": round(sum(scores["r_at_k"]) / max(1, len(scores["r_at_k"])), 3),
            f"Hit-Rate@{k_eval}": round(sum(scores["hit_rate"]) / max(1, len(scores["hit_rate"])), 3),
            "MRR": round(sum(scores["mrr"]) / max(1, len(scores["mrr"])), 3),
            f"nDCG@{k_eval}": round(sum(scores["ndcg"]) / max(1, len(scores["ndcg"])), 3),
            f"Precision@{k_eval}_ci95": bootstrap_ci(scores["p_at_k"]),
            f"Recall@{k_eval}_ci95": bootstrap_ci(scores["r_at_k"]),
            "MRR_ci95": bootstrap_ci(scores["mrr"]),
            f"nDCG@{k_eval}_ci95": bootstrap_ci(scores["ndcg"]),
        }

    if include_details:
        return {
            "summary": summary,
            "per_query": per_query_rows,
            "n_queries": len(queries),
            "small_n_warning": len(queries) < 20,
        }

    return summary
