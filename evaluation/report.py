"""
Evaluation runner and honest report generator for ResearchLens AI.
By default evaluates ONLY human_verified == True ground-truth labels and refuses
to report benchmark metrics (marking TODO(human)) when human annotations are missing.
"""

import argparse
import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from core.config import settings
from core.llm import get_llm_client
from database.db_manager import DatabaseManager
from evaluation.eval_extraction import evaluate_extraction, load_human_verified_testset
from evaluation.eval_rag import evaluate_rag
from evaluation.eval_retrieval import evaluate_retrieval_ablation

logger = logging.getLogger("researchlens.eval.report")


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _check_llm_health() -> tuple[bool, str, str]:
    """Verifies LLM client availability; returns (ok, status_msg, model_name)."""
    client = get_llm_client()
    res = client.health_check()
    if isinstance(res, dict):
        ok = res.get("status") == "healthy"
        msg = str(res.get("message", ""))
        model = str(res.get("model", getattr(client, "model_name", "unknown")))
        return ok, msg, model
    if isinstance(res, tuple) and len(res) >= 2:
        ok = bool(res[0])
        msg = str(res[1])
        model = str(getattr(client, "model_name", "unknown"))
        return ok, msg, model
    return False, "Unrecognized health_check response", "unknown"


def _write_json(path: str, data: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _write_text(path: str, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def run_human_evaluation(
    testset_dir: str = "evaluation/testset",
    results_json_path: str = "evaluation/results.json",
    output_md_path: str = "evaluation/RESULTS.md",
    allow_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Runs honest evaluation ONLY against annotations explicitly marked human_verified == True.
    If zero human-verified labels exist, refuses to report metrics, logs what is missing,
    and writes structured TODO(human) artifacts into evaluation/results.json and RESULTS.md.
    """
    loaded = load_human_verified_testset(testset_dir)
    n_ext = len(loaded["extractions"])
    n_ret = len(loaded["retrieval_queries"])
    n_rag = len(loaded["rag_questions"])
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    git_commit = _get_git_commit()

    if n_ext == 0 and n_ret == 0 and n_rag == 0:
        missing = loaded["unverified_files"] or [f"{testset_dir} (no human_verified=true JSON files found)"]
        msg = (
            f"Evaluation refused: 0 human-verified annotations found in '{testset_dir}'. "
            f"Unverified/blank sheets: {len(missing)}"
        )
        logger.warning(msg)
        print(msg)
        for mf in missing:
            print(f"  - Missing human_verified=true labels: {mf}")

        payload: Dict[str, Any] = {
            "status": "incomplete_human_labels",
            "date": run_date,
            "git_commit": git_commit,
            "testset_dir": testset_dir,
            "human_verified_papers": 0,
            "human_verified_queries": 0,
            "human_verified_rag_questions": 0,
            "missing_or_unverified_files": missing,
            "extraction": None,
            "retrieval": None,
            "rag": None,
            "note": "TODO(human): Fill real-paper labelling sheets/templates and set \"human_verified\": true.",
        }
        _write_json(results_json_path, payload)

        md_lines: List[str] = [
            "# ResearchLens AI: Empirical Evaluation & Ablation Results",
            "",
            "> **Status:** `Refused — Incomplete Human Labels` (**TODO(human)**)",
            f"> **Date:** `{run_date}` | **Git Commit:** `{git_commit}`",
            f"> **Human-Verified Test Directory:** `{testset_dir}` (`0` papers, `0` queries, `0` RAG questions)",
            "",
            "## Why Metrics Are Not Reported",
            "",
            "No real-paper ground-truth files in `evaluation/testset/` are currently marked `\"human_verified\": true` "
            "with non-placeholder answers. Per project scientific integrity rules, synthetic fixture numbers are isolated "
            "under `evaluation/smoke_synthetic/` and are **not** reported as benchmark metrics.",
            "",
            "| Benchmark Suite | Metric | Status |",
            "| --- | --- | --- |",
            "| Retrieval Ablation (Dense / BM25 / Hybrid / Rerank) | Precision@3, Recall@3, Hit-Rate@3, MRR, nDCG@3 | `TODO(human)` — Not reported (0 verified queries) |",
            "| Grounded Component Extraction | Per-field Precision, Recall, F1 | `TODO(human)` — Not reported (0 verified papers) |",
            "| Conversational RAG Faithfulness | Answer Support, Citations, Unanswerable Rate | `TODO(human)` — Not reported (0 verified questions) |",
            "",
            "## Missing / Unverified Annotation Sheets",
            "",
        ]
        for mf in missing:
            md_lines.append(f"- `{mf}` (`human_verified != true` or blank `FILL_ME` fields)")
        md_lines.extend([
            "",
            "## How to Complete Evaluation (`TODO(human)`)",
            "",
            "1. See `evaluation/label_kit/README.md` for annotation instructions.",
            "2. Fill the JSON templates in `evaluation/testset/` (or annotated copies) and set `\"human_verified\": true`.",
            "3. Re-run `.\\venv\\Scripts\\python.exe -m evaluation.report`.",
            "",
        ])
        _write_text(output_md_path, "\n".join(md_lines))
        return payload

    llm_ok, llm_msg, model_name = _check_llm_health()
    if not llm_ok and not allow_fallback:
        raise RuntimeError(
            f"Evaluation aborted: LLM health check failed ({llm_msg}). "
            "Configure a working LLM provider/API key, or pass --allow-fallback for fallback mode."
        )

    db = DatabaseManager()
    collections = db.list_collections()
    if not collections:
        raise ValueError("No database collections found to evaluate.")
    col_id = collections[0]["id"]
    col_name = collections[0]["name"]

    ext_res = evaluate_extraction(loaded["extractions"], db) if n_ext > 0 else None
    ret_res = (
        evaluate_retrieval_ablation(loaded["retrieval_queries"], col_id, db, k_eval=3, include_details=True)
        if n_ret > 0
        else None
    )
    rag_res = evaluate_rag(loaded["rag_questions"], col_id, db) if n_rag > 0 else None

    payload = {
        "status": "complete",
        "date": run_date,
        "git_commit": git_commit,
        "collection_id": col_id,
        "collection_name": col_name,
        "provider": settings.llm_provider,
        "model": model_name,
        "fallback_mode": not llm_ok,
        "human_verified_papers": n_ext,
        "human_verified_queries": n_ret,
        "human_verified_rag_questions": n_rag,
        "verified_files": loaded["verified_files"],
        "missing_or_unverified_files": loaded["unverified_files"],
        "extraction": ext_res,
        "retrieval": ret_res,
        "rag": rag_res,
    }
    _write_json(results_json_path, payload)

    md_lines = _format_markdown_report(
        title="ResearchLens AI: Human-Verified Empirical Evaluation Results",
        col_name=col_name,
        col_id=col_id,
        model_name=model_name,
        run_date=run_date,
        git_commit=git_commit,
        label_source=f"Human-verified annotations ({testset_dir})",
        fallback_mode=not llm_ok,
        llm_msg=llm_msg,
        ext_res=ext_res,
        ret_details=ret_res,
        rag_res=rag_res,
        n_papers=n_ext,
        n_queries=n_ret,
        n_rag=n_rag,
        is_synthetic=False,
    )
    _write_text(output_md_path, "\n".join(md_lines))
    return payload


def _format_markdown_report(
    *,
    title: str,
    col_name: str,
    col_id: str,
    model_name: str,
    run_date: str,
    git_commit: str,
    label_source: str,
    fallback_mode: bool,
    llm_msg: str,
    ext_res: Dict[str, Any] | None,
    ret_details: Dict[str, Any] | None,
    rag_res: Dict[str, Any] | None,
    n_papers: int,
    n_queries: int,
    n_rag: int,
    is_synthetic: bool,
) -> List[str]:
    lines: List[str] = [f"# {title}", ""]
    if is_synthetic:
        lines.append("> **SYNTHETIC PIPELINE SMOKE CHECK ONLY — NOT REAL-PAPER BENCHMARK METRICS**")
    if fallback_mode:
        lines.append("> **FALLBACK MODE - NOT COMPARABLE**")
        lines.append(f"> LLM health check failed (`{llm_msg}`); metrics reflect extractive fallback.\n")

    lines.extend([
        f"> **Evaluated Collection:** `{col_name}` (ID: `{col_id}`)",
        f"> **Provider / Model:** `{settings.llm_provider}` / `{model_name}`",
        f"> **Date:** `{run_date}` | **Git Commit:** `{git_commit}`",
        "> **Embedding Model:** `BAAI/bge-small-en-v1.5` | **Cross-Encoder:** `ms-marco-MiniLM-L-6-v2`",
        f"> **Label Source:** {label_source}",
        f"> **Sample Size:** {n_papers} papers, {n_queries} retrieval queries, {n_rag} RAG questions",
        "",
    ])
    if ret_details and ret_details.get("small_n_warning"):
        lines.append(
            f"> [!WARNING]\n> **Small Sample Size Warning:** Only `{n_queries}` retrieval queries evaluated (`n < 20`). "
            "Treat percentages carefully alongside the reported 95% bootstrap confidence intervals.\n"
        )

    lines.append("## 1. Information Retrieval Ablation Study (Precision@3, Recall@3, Hit-Rate@3, MRR, nDCG@3)\n")
    if ret_details:
        summary = ret_details["summary"]
        lines.append("| Retrieval Pipeline | Precision@3 (95% CI) | Recall@3 (95% CI) | Hit-Rate@3 | MRR (95% CI) | nDCG@3 (95% CI) |")
        lines.append("|:---|:---:|:---:|:---:|:---:|:---:|")
        for mode, m in summary.items():
            p_ci = m.get("Precision@3_ci95", (m["Precision@3"], m["Precision@3"]))
            r_ci = m.get("Recall@3_ci95", (m["Recall@3"], m["Recall@3"]))
            m_ci = m.get("MRR_ci95", (m["MRR"], m["MRR"]))
            n_ci = m.get("nDCG@3_ci95", (m["nDCG@3"], m["nDCG@3"]))
            lines.append(
                f"| **{mode}** | {m['Precision@3']:.3f} [{p_ci[0]:.2f}, {p_ci[1]:.2f}] | "
                f"{m['Recall@3']:.3f} [{r_ci[0]:.2f}, {r_ci[1]:.2f}] | {m.get('Hit-Rate@3', 0.0):.3f} | "
                f"{m['MRR']:.3f} [{m_ci[0]:.2f}, {m_ci[1]:.2f}] | {m['nDCG@3']:.3f} [{n_ci[0]:.2f}, {n_ci[1]:.2f}] |"
            )
    else:
        lines.append("`TODO(human)` — No human-verified retrieval queries supplied.")

    lines.extend(["", "## 2. Evidence-Grounded Extraction Benchmark", ""])
    if ext_res:
        lines.append(
            f"- **Overall Macro P / R / F1:** `{ext_res.get('overall_precision', 0.0):.3f}` / "
            f"`{ext_res.get('overall_recall', 0.0):.3f}` / `{ext_res['overall_f1']:.3f}`"
        )
        lines.append(f"- **Evidence Quote Verification Accuracy:** `{ext_res['quote_verification_accuracy'] * 100:.1f}%` (n={ext_res.get('quote_sample_size', 0)})\n")
        lines.append("| Research Component | Precision | Recall | F1-Score | Support |")
        lines.append("|:---|:---:|:---:|:---:|:---:|")
        for f_name, m in ext_res["per_field"].items():
            lines.append(f"| **{f_name}** | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m.get('support', 0)} |")
    else:
        lines.append("`TODO(human)` — No human-verified extraction papers supplied.")

    lines.extend(["", "## 3. Conversational RAG Faithfulness & Citation Accuracy", ""])
    if rag_res:
        lines.append(f"- **Answer Faithfulness (Supported Claims):** `{rag_res['answer_faithfulness'] * 100:.1f}%`")
        lines.append(f"- **Citation Grounding Accuracy:** `{rag_res['citation_accuracy'] * 100:.1f}%`")
        lines.append(f"- **Insufficient Evidence Detection Accuracy:** `{rag_res['insufficient_evidence_accuracy'] * 100:.1f}%`\n")
    else:
        lines.append("`TODO(human)` — No human-verified RAG questions supplied.")

    return lines


def run_evaluation_suite(
    gold_path: str = "evaluation/testset/gold_testset.json",
    output_path: str = "evaluation/smoke_synthetic/smoke_results.md",
    allow_fallback: bool = False,
    db_path: str | None = None,
    index_dir: str | None = None,
) -> Dict[str, Any]:
    """
    Runs the synthetic fixture pipeline sanity suite (isolated from real-paper RESULTS.md).
    Preserved for automated CI smoke verification.
    """
    if not os.path.exists(gold_path):
        raise FileNotFoundError(f"Gold test set not found at {gold_path}")

    llm_ok, llm_msg, model_name = _check_llm_health()
    if not llm_ok and not allow_fallback:
        raise RuntimeError(
            f"Evaluation aborted: LLM health check failed ({llm_msg}). "
            "Configure a working LLM provider/API key, or pass --allow-fallback for fallback mode."
        )

    fallback_mode = not llm_ok
    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    git_commit = _get_git_commit()

    with open(gold_path, "r", encoding="utf-8") as f:
        gold_data = json.load(f)

    db = DatabaseManager(db_path=db_path) if db_path else DatabaseManager()
    collections = db.list_collections()
    if not collections:
        raise ValueError("No database collections found to evaluate.")

    col_id = collections[0]["id"]
    col_name = collections[0]["name"]

    ext_results = evaluate_extraction(gold_data["extractions"], db)
    ret_details = evaluate_retrieval_ablation(
        gold_data["retrieval_queries"], col_id, db, k_eval=3, include_details=True, index_dir=index_dir
    )
    rag_results = evaluate_rag(gold_data["rag_questions"], col_id, db)

    lines = _format_markdown_report(
        title="ResearchLens AI: Synthetic Pipeline Smoke Check",
        col_name=col_name,
        col_id=col_id,
        model_name=model_name,
        run_date=run_date,
        git_commit=git_commit,
        label_source=f"Synthetic smoke fixture (`{gold_path}`)",
        fallback_mode=fallback_mode,
        llm_msg=llm_msg,
        ext_res=ext_results,
        ret_details=ret_details,
        rag_res=rag_results,
        n_papers=len(gold_data.get("extractions", [])),
        n_queries=len(gold_data.get("retrieval_queries", [])),
        n_rag=len(gold_data.get("rag_questions", [])),
        is_synthetic=True,
    )
    _write_text(output_path, "\n".join(lines))

    return {
        "is_synthetic_smoke": True,
        "retrieval": ret_details["summary"],
        "retrieval_details": ret_details,
        "extraction": ext_results,
        "rag": rag_results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run honest ResearchLens AI evaluation.")
    parser.add_argument("--testset-dir", default="evaluation/testset")
    parser.add_argument("--results-json", default="evaluation/results.json")
    parser.add_argument("--output-path", default="evaluation/RESULTS.md")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run isolated synthetic pipeline smoke check.")
    parser.add_argument("--gold-path", default="evaluation/testset/gold_testset.json")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow extractive fallback mode when LLM check fails.")
    args = parser.parse_args()

    if args.synthetic_smoke:
        run_evaluation_suite(
            gold_path=args.gold_path,
            output_path="evaluation/smoke_synthetic/smoke_results.md",
            allow_fallback=args.allow_fallback,
        )
    else:
        run_human_evaluation(
            testset_dir=args.testset_dir,
            results_json_path=args.results_json,
            output_md_path=args.output_path,
            allow_fallback=args.allow_fallback,
        )
