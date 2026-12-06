"""
Phase 5 TDD tests for Honest Evaluation Harness:
- D1: Genuine item/token Precision, Recall, F1 (no hardcoded * 0.95) & human_verified loader
- D2: Human (paper, page) retrieval P@K, Recall@K, Hit-Rate@K, MRR, nDCG@K, per-query table, bootstrap CI, small-n warning
- D16: Strict refusal when human labels are missing, results.json + RESULTS.md TODO(human), smoke_synthetic isolation, label_kit
"""

import json
import math
from pathlib import Path

from core.schemas import ExtractedField, PageSchema
from database.db_manager import DatabaseManager
from evaluation.eval_extraction import (
    compute_item_set_prf,
    evaluate_extraction,
    load_human_verified_testset,
)
from evaluation.eval_retrieval import bootstrap_ci, evaluate_retrieval_ablation
from evaluation.report import run_human_evaluation


def test_d1_item_set_prf_no_fake_multiplier():
    # Gold has 2 items, pred has 1 -> Precision=1.0, Recall=0.5, F1=0.667
    p, r, f1 = compute_item_set_prf("HotpotQA, 2WikiMQA", "HotpotQA")
    assert math.isclose(p, 1.0, abs_tol=1e-3)
    assert math.isclose(r, 0.5, abs_tol=1e-3)
    assert math.isclose(f1, 2 * 1.0 * 0.5 / 1.5, abs_tol=1e-2)
    assert not math.isclose(r, p * 0.95, abs_tol=1e-3)

    # Gold has 1 item, pred has 2 -> Precision=0.5, Recall=1.0
    p2, r2, f1_2 = compute_item_set_prf("HotpotQA", "HotpotQA, MusiQue")
    assert math.isclose(p2, 0.5, abs_tol=1e-3)
    assert math.isclose(r2, 1.0, abs_tol=1e-3)
    assert math.isclose(f1_2, 2 * 0.5 * 1.0 / 1.5, abs_tol=1e-2)


def test_d1_evaluate_extraction_real_recall_per_field(tmp_path):
    db = DatabaseManager(str(tmp_path / "eval_ext.db"))
    cid = db.create_collection("C")
    pid = db.insert_paper(cid, "h1", "p1.pdf", "p1.pdf", "Paper One", n_pages=2)
    db.insert_pages(pid, [PageSchema(paper_id=pid, page_number=1, text="We test on HotpotQA and MusiQue.")])
    from modules.research_extraction import CORE_FIELDS

    # Seed all 9 cached fields so extract_paper_components reads DB cache without invoking LLM
    for fn in CORE_FIELDS:
        db.insert_or_update_extraction(
            pid,
            ExtractedField(
                field_name=fn,
                value="HotpotQA" if fn == "datasets" else "Not stated in paper",
                evidence_quote="HotpotQA" if fn == "datasets" else "",
                page=1,
                confidence=0.9 if fn == "datasets" else 0.0,
                verified=fn == "datasets",
                user_override=True,
            ),
        )

    gold_items = [{"filename": "p1.pdf", "gold_fields": {"datasets": "HotpotQA, MusiQue"}}]
    res = evaluate_extraction(gold_items, db)
    ds = res["per_field"]["datasets"]
    assert math.isclose(ds["precision"], 1.0, abs_tol=1e-2)
    assert math.isclose(ds["recall"], 0.5, abs_tol=1e-2)
    assert ds["support"] == 1


def test_d1_load_human_verified_filters_placeholders(tmp_path):
    # Blank placeholder sheet without human_verified=true
    unverified = {
        "filename": "unlabelled.pdf",
        "gold_fields": {"objective": "FILL_ME"},
        "retrieval_queries": [{"query": "FILL_SEARCH_QUERY_HERE", "relevant_keywords": ["keyword1"]}],
        "rag_questions": [{"question": "FILL_RAG_QUESTION_HERE", "expected_answer_contains": ["x"]}],
    }
    (tmp_path / "unlabelled_template.json").write_text(json.dumps(unverified), encoding="utf-8")

    # Verified sheet with human_verified=True
    verified = {
        "filename": "real_verified.pdf",
        "human_verified": True,
        "gold_fields": {"objective": "Evaluate long-context QA.", "methodology": "Dual retrieval"},
        "retrieval_queries": [
            {
                "query": "How does Dual retrieval select passages?",
                "relevant_pages": [{"filename": "real_verified.pdf", "page": 3}],
                "relevant_keywords": ["dual", "passages"],
            }
        ],
        "rag_questions": [
            {
                "question": "What dataset does Dual retrieval target?",
                "expected_answer_contains": ["HotpotQA"],
                "expected_citations": ["real_verified.pdf, p. 4"],
                "is_insufficient": False,
            }
        ],
    }
    (tmp_path / "real_verified_template.json").write_text(json.dumps(verified), encoding="utf-8")

    loaded = load_human_verified_testset(str(tmp_path))
    assert len(loaded["extractions"]) == 1
    assert loaded["extractions"][0]["filename"] == "real_verified.pdf"
    assert len(loaded["retrieval_queries"]) == 1
    assert len(loaded["rag_questions"]) == 1
    assert "unlabelled_template.json" in [Path(p).name for p in loaded["unverified_files"]]


def test_d2_retrieval_page_judgments_bootstrap_and_small_n(tmp_path):
    db = DatabaseManager(str(tmp_path / "eval_ret.db"))
    cid = db.create_collection("RetCol")
    pid = db.insert_paper(cid, "hr", "paper_ret.pdf", "paper_ret.pdf", "LongRAG Paper", n_pages=5)
    db.update_paper_status(pid, "ready", "Indexed")
    chunks = [
        {"id": "c1", "paper_id": pid, "chunk_index": 0, "page_start": 3, "page_end": 3, "section_name": "Methodology", "text": "Dual perspective retriever combines coarse global context and fine chunk evidence.", "token_count": 12},
        {"id": "c2", "paper_id": pid, "chunk_index": 1, "page_start": 1, "page_end": 1, "section_name": "Introduction", "text": "Long language models struggle with extreme input length.", "token_count": 9},
        {"id": "c3", "paper_id": pid, "chunk_index": 2, "page_start": 2, "page_end": 2, "section_name": "Related Work", "text": "Standard dense retrieval encodes fixed passages into vectors.", "token_count": 9},
        {"id": "c4", "paper_id": pid, "chunk_index": 3, "page_start": 5, "page_end": 5, "section_name": "Conclusion", "text": "Summary outlines experimental gains across three benchmarks.", "token_count": 9},
        {"id": "c5", "paper_id": pid, "chunk_index": 4, "page_start": 6, "page_end": 6, "section_name": "Limitations", "text": "Future evaluations will examine latency and memory bottlenecks.", "token_count": 9},
    ]
    db.insert_chunks(chunks)

    # Gold specifies TWO relevant pages (p.3 and p.4), whereas index only contains p.3 => max Recall@3 = 0.5, Hit-Rate@3 = 1.0
    queries = [
        {
            "query": "coarse global context fine chunk evidence",
            "relevant_pages": [
                {"filename": "paper_ret.pdf", "page": 3},
                {"filename": "paper_ret.pdf", "page": 4},
            ],
            "relevant_keywords": ["coarse", "fine"],
        }
    ]
    res = evaluate_retrieval_ablation(
        queries,
        cid,
        db,
        k_eval=3,
        include_details=True,
        index_dir=str(tmp_path / "idx"),
    )
    assert res["small_n_warning"] is True
    assert res["n_queries"] == 1
    assert len(res["per_query"]) >= 4  # 4 retrieval modes per query
    bm25_metrics = res["summary"]["BM25 Only"]
    assert "Hit-Rate@3" in bm25_metrics
    assert math.isclose(bm25_metrics["Recall@3"], 0.5, abs_tol=1e-3)
    assert math.isclose(bm25_metrics["Hit-Rate@3"], 1.0, abs_tol=1e-3)
    assert "Precision@3_ci95" in bm25_metrics

    lo, hi = bootstrap_ci([0.2, 0.4, 0.6, 0.8])
    assert lo <= 0.5 <= hi


def test_d16_run_human_evaluation_refuses_when_labels_missing(tmp_path):
    # Create unverified directory (like current repo evaluation/testset/)
    unverified_dir = tmp_path / "testset"
    unverified_dir.mkdir()
    (unverified_dir / "paperA_template.json").write_text(
        json.dumps({"filename": "paperA.pdf", "gold_fields": {"objective": "FILL_ME"}}),
        encoding="utf-8",
    )

    out_md = tmp_path / "RESULTS.md"
    out_json = tmp_path / "results.json"

    res = run_human_evaluation(
        testset_dir=str(unverified_dir),
        results_json_path=str(out_json),
        output_md_path=str(out_md),
    )
    assert res["status"] == "incomplete_human_labels"
    assert res["human_verified_papers"] == 0
    assert out_json.exists()
    assert out_md.exists()

    json_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert json_payload["status"] == "incomplete_human_labels"
    assert "paperA_template.json" in " ".join(json_payload["missing_or_unverified_files"])

    md_text = out_md.read_text(encoding="utf-8")
    assert "TODO(human)" in md_text
    assert "Refused" in md_text or "Not reported" in md_text


def test_d16_label_kit_and_smoke_synthetic(tmp_path):
    from evaluation.label_kit.build_kit import build_label_kit
    from evaluation.smoke_synthetic.run_smoke import run_synthetic_smoke

    kit_dir = tmp_path / "label_kit_out"
    kit_res = build_label_kit(out_dir=str(kit_dir))
    assert (kit_dir / "README.md").exists()
    assert "human_verified" in (kit_dir / "README.md").read_text(encoding="utf-8")
    assert kit_res["created"] is True

    smoke_json = tmp_path / "smoke_results.json"
    smoke_md = tmp_path / "smoke_results.md"
    smoke_res = run_synthetic_smoke(
        output_md_path=str(smoke_md),
        output_json_path=str(smoke_json),
        allow_fallback=True,
    )
    assert smoke_res["is_synthetic_smoke"] is True
    assert smoke_json.exists()
    assert "SYNTHETIC" in smoke_md.read_text(encoding="utf-8").upper()
