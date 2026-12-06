"""
Evaluation harness: Structured Research Extraction benchmark.
Computes genuine item-set / token Precision, Recall, F1 (never hardcoded multipliers)
and supports strict filtering for human_verified == True real-paper annotations.
"""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from rapidfuzz import fuzz

from database.db_manager import DatabaseManager
from modules.research_extraction import extract_paper_components

logger = logging.getLogger("researchlens.eval.extraction")

_PLACEHOLDER_PREFIXES = (
    "FILL_ME",
    "FILL_VERBATIM_QUOTE",
    "FILL_SEARCH_QUERY_HERE",
    "FILL_RAG_QUESTION_HERE",
    "[Enter",
    "[e.g.",
)

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "to", "using", "with",
}


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    s = str(value).strip()
    if not s:
        return True
    return any(s.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\.\-\+% ]", " ", text.lower())).strip()


def _extract_units(text: str) -> Tuple[List[str], bool]:
    """
    Splits structured field value into comparison units.
    Returns (units, is_item_list):
    - Multi-item comma/semicolon lists split cleanly into distinct items.
    - Narrative prose splits into meaningful normalized non-stopword tokens.
    """
    norm = text.strip()
    if "," in norm or ";" in norm:
        parts = [p.strip() for p in re.split(r"[,;]+", norm) if p.strip()]
        # Only treat as item list if segments look concise (datasets/metrics/models)
        if parts and max(len(p.split()) for p in parts) <= 5:
            return [_normalize_text(p) for p in parts if _normalize_text(p)], True

    tokens = [
        t for t in _normalize_text(norm).split()
        if t and t not in _STOPWORDS
    ]
    return tokens, False


def compute_item_set_prf(gold_text: str, pred_text: str) -> Tuple[float, float, float]:
    """
    Computes genuine (precision, recall, f1) between gold_text and pred_text.
    Uses bipartite soft matching (fuzz.ratio >= 85) for item lists (datasets/metrics/algorithms)
    and bag-of-content-tokens matching for prose descriptions.
    Never applies hardcoded multipliers.
    """
    gold_clean = str(gold_text or "").strip()
    pred_clean = str(pred_text or "").strip()

    gold_not_stated = not gold_clean or gold_clean.lower() == "not stated in paper"
    pred_not_stated = not pred_clean or pred_clean.lower() == "not stated in paper"

    if gold_not_stated and pred_not_stated:
        return 1.0, 1.0, 1.0
    if gold_not_stated != pred_not_stated:
        return 0.0, 0.0, 0.0

    gold_units, g_is_list = _extract_units(gold_clean)
    pred_units, p_is_list = _extract_units(pred_clean)

    # Deduplicate units preserving deterministically
    gold_unique = list(dict.fromkeys(gold_units))
    pred_unique = list(dict.fromkeys(pred_units))

    if not gold_unique or not pred_unique:
        return 0.0, 0.0, 0.0

    if g_is_list or p_is_list:
        # Bipartite greedy matching on normalized items
        matched_pred: Set[int] = set()
        tp = 0
        for g_item in gold_unique:
            best_idx = -1
            best_sim = 0.0
            for idx, p_item in enumerate(pred_unique):
                if idx in matched_pred:
                    continue
                sim = 100.0 if g_item == p_item else fuzz.ratio(g_item, p_item)
                if sim >= 85.0 and sim > best_sim:
                    best_sim = sim
                    best_idx = idx
            if best_idx >= 0:
                matched_pred.add(best_idx)
                tp += 1
        precision = tp / len(pred_unique)
        recall = tp / len(gold_unique)
    else:
        gold_set = set(gold_unique)
        pred_set = set(pred_unique)
        tp = len(gold_set & pred_set)
        precision = tp / len(pred_set)
        recall = tp / len(gold_set)

    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def evaluate_extraction(
    gold_data: List[Dict[str, Any]],
    db: DatabaseManager,
) -> Dict[str, Any]:
    """
    Compares extracted fields against gold references using real precision, recall, F1,
    and quote verification accuracy.
    """
    field_p: Dict[str, List[float]] = {}
    field_r: Dict[str, List[float]] = {}
    field_f1: Dict[str, List[float]] = {}
    quote_verifications: List[float] = []
    failure_cases: List[Dict[str, Any]] = []

    for item in gold_data:
        filename = item["filename"]
        gold_fields = item.get("gold_fields", {})

        with db.get_connection() as conn:
            cursor = conn.execute("SELECT id FROM papers WHERE filename = ?", (filename,))
            row = cursor.fetchone()
            if not row:
                continue
            paper_id = row["id"]

        extractions = extract_paper_components(paper_id, db)

        for f_name, gold_val in gold_fields.items():
            ext = extractions.get(f_name)
            pred_val = ext.value if ext else "Not stated in paper"

            prec, rec, f1 = compute_item_set_prf(gold_val, pred_val)
            field_p.setdefault(f_name, []).append(prec)
            field_r.setdefault(f_name, []).append(rec)
            field_f1.setdefault(f_name, []).append(f1)

            if f1 < 0.5:
                failure_cases.append(
                    {
                        "filename": filename,
                        "field": f_name,
                        "gold": gold_val,
                        "predicted": pred_val,
                        "f1": round(f1, 3),
                    }
                )

            if ext and ext.evidence_quote:
                quote_verifications.append(1.0 if ext.verified else 0.0)

    results_by_field: Dict[str, Dict[str, Any]] = {}
    all_p: List[float] = []
    all_r: List[float] = []
    all_f1: List[float] = []

    for f_name in field_f1:
        ps = field_p[f_name]
        rs = field_r[f_name]
        f1s = field_f1[f_name]
        results_by_field[f_name] = {
            "precision": round(sum(ps) / max(1, len(ps)), 3),
            "recall": round(sum(rs) / max(1, len(rs)), 3),
            "f1": round(sum(f1s) / max(1, len(f1s)), 3),
            "support": len(f1s),
        }
        all_p.extend(ps)
        all_r.extend(rs)
        all_f1.extend(f1s)

    overall_p = round(sum(all_p) / max(1, len(all_p)), 3) if all_p else 0.0
    overall_r = round(sum(all_r) / max(1, len(all_r)), 3) if all_r else 0.0
    overall_f1 = round(sum(all_f1) / max(1, len(all_f1)), 3) if all_f1 else 0.0
    quote_acc = (
        round(sum(quote_verifications) / len(quote_verifications), 3)
        if quote_verifications
        else 0.0
    )

    return {
        "per_field": results_by_field,
        "overall_precision": overall_p,
        "overall_recall": overall_r,
        "overall_f1": overall_f1,
        "quote_verification_accuracy": quote_acc,
        "quote_sample_size": len(quote_verifications),
        "failure_cases": failure_cases,
    }


def load_human_verified_testset(testset_dir: str = "evaluation/testset") -> Dict[str, Any]:
    """
    Loads ONLY annotations explicitly marked human_verified == True without placeholders.
    Ignores synthetic fixtures (gold_testset.json) and blank templates.
    Returns verified subsets alongside lists of missing/unverified files.
    """
    tdir = Path(testset_dir)
    extractions: List[Dict[str, Any]] = []
    retrieval_queries: List[Dict[str, Any]] = []
    rag_questions: List[Dict[str, Any]] = []
    verified_files: List[str] = []
    unverified_files: List[str] = []

    if not tdir.exists():
        return {
            "extractions": extractions,
            "retrieval_queries": retrieval_queries,
            "rag_questions": rag_questions,
            "verified_files": verified_files,
            "unverified_files": unverified_files,
        }

    for json_path in sorted(tdir.glob("*.json")):
        if json_path.name == "gold_testset.json":
            continue
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            unverified_files.append(str(json_path))
            continue

        if payload.get("human_verified") is not True:
            unverified_files.append(str(json_path))
            continue

        # Filter non-placeholder gold_fields
        raw_fields = payload.get("gold_fields", {})
        clean_fields = {
            k: v for k, v in raw_fields.items() if isinstance(v, str) and not _is_placeholder(v)
        }
        has_valid_content = False
        if clean_fields:
            extractions.append(
                {"filename": payload.get("filename", json_path.stem), "gold_fields": clean_fields}
            )
            has_valid_content = True

        for q in payload.get("retrieval_queries", []):
            if not _is_placeholder(q.get("query")):
                retrieval_queries.append(q)
                has_valid_content = True

        for qa in payload.get("rag_questions", []):
            if not _is_placeholder(qa.get("question")):
                rag_questions.append(qa)
                has_valid_content = True

        if has_valid_content:
            verified_files.append(str(json_path))
        else:
            unverified_files.append(str(json_path))

    return {
        "extractions": extractions,
        "retrieval_queries": retrieval_queries,
        "rag_questions": rag_questions,
        "verified_files": verified_files,
        "unverified_files": unverified_files,
    }
