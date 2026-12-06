r"""
Synchronizes evaluation metrics/status from evaluation/results.json into
README.md and docs/PROJECT_REPORT_NOTES.md between SYNC_EVAL markers.

Usage:
    .\venv\Scripts\python.exe scripts/sync_docs.py
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

START_MARKER = "<!-- SYNC_EVAL_START -->"
END_MARKER = "<!-- SYNC_EVAL_END -->"


def render_eval_block(results: Dict[str, Any]) -> str:
    """Renders an honest evaluation Markdown section from evaluation/results.json."""
    status = results.get("status", "incomplete_human_labels")
    date_str = results.get("date", "unknown")
    commit_str = results.get("git_commit", "unknown")

    if status != "complete":
        missing = results.get("missing_or_unverified_files", [])
        lines: List[str] = [
            "> **Evaluation Status:** `Refused — Incomplete Human Labels (TODO(human))`  ",
            f"> **Last Checked:** `{date_str}` (`{commit_str}`)",
            "",
            "No real-paper annotation files in `evaluation/testset/` are currently marked `\"human_verified\": true` "
            "with non-placeholder labels. Real benchmark scores are intentionally **not fabricated**:",
            "",
            "| Suite | Metrics | Real-Paper Status |",
            "| --- | --- | --- |",
            "| Retrieval Ablation (Dense / BM25 / Hybrid / Rerank) | Precision@3, Recall@3, Hit-Rate@3, MRR, nDCG@3 | `TODO(human)` — Awaiting human relevance judgments |",
            "| Grounded Extraction (9 Fields) | Macro P / R / F1, Quote Verification | `TODO(human)` — Awaiting human gold fields |",
            "| Conversational RAG Faithfulness | Support Score, Citations, Unanswerable Rate | `TODO(human)` — Awaiting human QA set |",
            "",
            f"Unverified template files detected: `{len(missing)}` (see [evaluation/RESULTS.md](evaluation/RESULTS.md) and "
            "[evaluation/label_kit/README.md](evaluation/label_kit/README.md)). Pipeline sanity tests on synthetic fixtures "
            "live separately in [evaluation/smoke_synthetic/smoke_results.md](evaluation/smoke_synthetic/smoke_results.md).",
        ]
        return "\n".join(lines)

    n_papers = results.get("human_verified_papers", 0)
    n_queries = results.get("human_verified_queries", 0)
    n_rag = results.get("human_verified_rag_questions", 0)
    model_name = results.get("model", "unknown")
    fallback_note = " (Fallback Mode)" if results.get("fallback_mode") else ""

    lines = [
        f"> **Evaluation Status:** `Human-Verified Complete{fallback_note}`  ",
        f"> **Model:** `{model_name}` | **Date:** `{date_str}` | **Commit:** `{commit_str}`  ",
        f"> **Verified Sample:** {n_papers} papers, {n_queries} retrieval queries, {n_rag} RAG questions",
        "",
    ]

    ret = results.get("retrieval")
    if ret and isinstance(ret.get("summary"), dict):
        lines.extend([
            "### Retrieval Ablation (`k=3`)",
            "",
            "| Pipeline | Precision@3 | Recall@3 | Hit-Rate@3 | MRR | nDCG@3 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mode, m in ret["summary"].items():
            lines.append(
                f"| **{mode}** | {m.get('Precision@3', 0.0):.3f} | {m.get('Recall@3', 0.0):.3f} | "
                f"{m.get('Hit-Rate@3', 0.0):.3f} | {m.get('MRR', 0.0):.3f} | {m.get('nDCG@3', 0.0):.3f} |"
            )
        lines.append("")

    ext = results.get("extraction")
    if ext:
        lines.extend([
            f"- **Extraction Macro P / R / F1:** `{ext.get('overall_precision', 0.0):.3f}` / "
            f"`{ext.get('overall_recall', 0.0):.3f}` / `{ext.get('overall_f1', 0.0):.3f}`",
            f"- **Quote Verification Accuracy:** `{ext.get('quote_verification_accuracy', 0.0) * 100:.1f}%`",
        ])

    rag = results.get("rag")
    if rag:
        lines.extend([
            f"- **RAG Answer Support:** `{rag.get('answer_faithfulness', 0.0) * 100:.1f}%` | "
            f"**Insufficient Evidence Accuracy:** `{rag.get('insufficient_evidence_accuracy', 0.0) * 100:.1f}%`",
        ])

    lines.append("\nSee [evaluation/RESULTS.md](evaluation/RESULTS.md) for confidence intervals and per-query logs.")
    return "\n".join(lines)


def _replace_sync_block(doc_text: str, new_block: str) -> str:
    if START_MARKER not in doc_text or END_MARKER not in doc_text:
        raise ValueError(f"Document is missing {START_MARKER} / {END_MARKER} markers.")
    before, rest = doc_text.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    return f"{before}{START_MARKER}\n{new_block.strip()}\n{END_MARKER}{after}"


def sync_documents(
    results_json_path: str = "evaluation/results.json",
    targets: tuple[str, ...] = ("README.md", "docs/PROJECT_REPORT_NOTES.md"),
) -> List[str]:
    """Reads results_json_path and updates SYNC_EVAL blocks inside all target docs."""
    rpath = Path(results_json_path)
    if not rpath.exists():
        raise FileNotFoundError(f"Evaluation results JSON not found at {results_json_path}")

    results = json.loads(rpath.read_text(encoding="utf-8"))
    block = render_eval_block(results)

    updated: List[str] = []
    for target in targets:
        tp = Path(target)
        if not tp.exists():
            continue
        orig = tp.read_text(encoding="utf-8")
        new_text = _replace_sync_block(orig, block)
        if new_text != orig:
            tp.write_text(new_text, encoding="utf-8")
        updated.append(str(tp))
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync evaluation results JSON into README & report docs.")
    parser.add_argument("--results-json", default="evaluation/results.json")
    args = parser.parse_args()
    changed = sync_documents(results_json_path=args.results_json)
    print("Synchronized docs:", changed)
