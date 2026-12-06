"""
Phase 6 tests for documentation synchronization (scripts/sync_docs.py).
"""

import json

from scripts.sync_docs import sync_documents


def test_sync_docs_incomplete_and_complete_modes(tmp_path):
    doc1 = tmp_path / "README.md"
    doc2 = tmp_path / "PROJECT_REPORT_NOTES.md"
    template = "# Header\n<!-- SYNC_EVAL_START -->\nstale\n<!-- SYNC_EVAL_END -->\nFooter\n"
    doc1.write_text(template, encoding="utf-8")
    doc2.write_text(template, encoding="utf-8")

    # 1. Incomplete human labels -> stamps TODO(human)
    res_json = tmp_path / "results.json"
    res_json.write_text(
        json.dumps(
            {
                "status": "incomplete_human_labels",
                "date": "2026-12-06 10:15 UTC",
                "git_commit": "abc1234",
                "missing_or_unverified_files": ["a.json", "b.json"],
            }
        ),
        encoding="utf-8",
    )
    sync_documents(results_json_path=str(res_json), targets=(str(doc1), str(doc2)))
    assert "TODO(human)" in doc1.read_text(encoding="utf-8")
    assert "Unverified template files detected: `2`" in doc2.read_text(encoding="utf-8")
    assert "stale" not in doc1.read_text(encoding="utf-8")

    # 2. Complete human labels -> renders real metrics deterministically
    res_json.write_text(
        json.dumps(
            {
                "status": "complete",
                "date": "2026-12-06 11:00 UTC",
                "git_commit": "def5678",
                "model": "gemini-3.5-flash-lite",
                "human_verified_papers": 5,
                "human_verified_queries": 12,
                "human_verified_rag_questions": 10,
                "retrieval": {
                    "summary": {
                        "Hybrid + Reranker": {
                            "Precision@3": 0.889,
                            "Recall@3": 0.917,
                            "Hit-Rate@3": 1.0,
                            "MRR": 0.917,
                            "nDCG@3": 0.902,
                        }
                    }
                },
                "extraction": {
                    "overall_precision": 0.81,
                    "overall_recall": 0.76,
                    "overall_f1": 0.784,
                    "quote_verification_accuracy": 0.92,
                },
                "rag": {
                    "answer_faithfulness": 0.88,
                    "insufficient_evidence_accuracy": 0.9,
                },
            }
        ),
        encoding="utf-8",
    )
    sync_documents(results_json_path=str(res_json), targets=(str(doc1), str(doc2)))
    txt = doc1.read_text(encoding="utf-8")
    assert "0.889" in txt
    assert "0.784" in txt
    assert "TODO(human)" not in txt
