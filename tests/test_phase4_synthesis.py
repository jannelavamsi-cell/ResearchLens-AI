"""
Phase 4 TDD tests for Paper Comparison (D18), Literature Review Grounding, and Research Gap Discovery.
"""

from unittest.mock import MagicMock, patch

from core.schemas import ComparisonCell, ExtractedField, PageSchema
from database.db_manager import DatabaseManager
from modules.literature_review import (
    cluster_papers_thematically,
    review_to_markdown,
    synthesize_literature_review,
)
from modules.paper_comparison import (
    build_comparison_matrix,
    check_comparability,
    generate_comparison_narrative,
    has_ranking_claims,
)
from modules.research_gap import discover_research_gaps


def _seed_two_papers(tmp_path, same_benchmark: bool = False):
    db = DatabaseManager(str(tmp_path / "phase4.db"))
    cid = db.create_collection("Phase4 Collection")

    p1 = db.insert_paper(cid, "h1", "p1.pdf", "p1.pdf", "LongRAG Framework", n_pages=10)
    db.update_paper_metadata(p1, title="LongRAG Framework", authors="Alice", year=2024)
    db.insert_pages(p1, [PageSchema(paper_id=p1, page_number=1, text="LongRAG achieves high score on HotpotQA.")])
    db.insert_or_update_extraction(p1, ExtractedField(field_name="objective", value="Multi-hop QA", evidence_quote="QA", page=1, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="methodology", value="Dual-perspective retrieval", evidence_quote="retrieval", page=3, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="algorithms", value="BM25 + Dense", evidence_quote="Dense", page=4, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="datasets", value="HotpotQA" if same_benchmark else "HotpotQA and 2WikiMQA", evidence_quote="HotpotQA", page=6, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="metrics", value="Exact Match (EM)", evidence_quote="Exact Match", page=6, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="results", value="58.4% EM on HotpotQA", evidence_quote="58.4", page=6, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="limitations", value="Document structure and table layout complexity hurts OCR", evidence_quote="table layout", page=9, verified=True))
    db.insert_or_update_extraction(p1, ExtractedField(field_name="future_work", value="Extend hierarchical layout chunking", evidence_quote="chunking", page=9, verified=True))

    p2 = db.insert_paper(cid, "h2", "p2.pdf", "p2.pdf", "RetrievalQA Study", n_pages=8)
    db.update_paper_metadata(p2, title="RetrievalQA Study", authors="Bob", year=2024)
    db.insert_pages(p2, [PageSchema(paper_id=p2, page_number=1, text="RetrievalQA adaptive benchmark study.")])
    db.insert_or_update_extraction(p2, ExtractedField(field_name="objective", value="Adaptive RAG", evidence_quote="Adaptive RAG", page=1, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="methodology", value="Uncertainty gating", evidence_quote="gating", page=3, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="algorithms", value="Self-RAG Gate", evidence_quote="Self-RAG", page=3, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="datasets", value="HotpotQA" if same_benchmark else "RetrievalQA (1,271 questions)", evidence_quote="RetrievalQA", page=4, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="metrics", value="Exact Match (EM)" if same_benchmark else "Retrieval Accuracy and F1", evidence_quote="Accuracy", page=4, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="results", value="64.2% Match score", evidence_quote="64.2", page=4, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="limitations", value="Complex formatting and visual layout remain challenging", evidence_quote="visual layout", page=7, verified=True))
    db.insert_or_update_extraction(p2, ExtractedField(field_name="future_work", value="Investigate benchmark contamination risks", evidence_quote="contamination", page=7, verified=True))

    return db, cid, [p1, p2]


# ---------------------------------------------------------------------------
# D18: Comparison Comparability & Ranking Filter
# ---------------------------------------------------------------------------


def test_comparability_detects_em_and_domain_datasets():
    matrix = {
        "papers": [{"title": "Paper A"}, {"title": "Paper B"}],
        "rows": {
            "datasets": [
                ComparisonCell(paper_id="1", field_name="datasets", value="2WikiMQA", evidence_quote="2WikiMQA", page=1),
                ComparisonCell(paper_id="2", field_name="datasets", value="MusiQue", evidence_quote="MusiQue", page=1),
            ],
            "metrics": [
                ComparisonCell(paper_id="1", field_name="metrics", value="Latency (ms)", evidence_quote="Latency", page=1),
                ComparisonCell(paper_id="2", field_name="metrics", value="ROUGE-L", evidence_quote="ROUGE-L", page=1),
            ],
        },
    }
    warn = check_comparability(matrix)
    assert warn.has_warning is True
    assert any("2WIKIMQA" in r.upper() or "MUSIQUE" in r.upper() or "DATASET" in r.upper() for r in warn.reasons)


def test_comparability_passes_when_dataset_and_metric_match(tmp_path):
    db, _cid, pids = _seed_two_papers(tmp_path, same_benchmark=True)
    matrix = build_comparison_matrix(pids, db)
    warn = check_comparability(matrix)
    assert warn.has_warning is False


@patch("modules.paper_comparison.get_llm_client")
def test_comparison_ranking_word_filter_blocks_invalid_winner(mock_get_llm, tmp_path):
    db, _cid, pids = _seed_two_papers(tmp_path, same_benchmark=False)
    matrix = build_comparison_matrix(pids, db)
    warn = check_comparability(matrix)
    assert warn.has_warning is True

    # Simulate LLM ignoring comparability warning and declaring a winner
    mock_client = MagicMock()
    mock_client.generate.return_value = (
        "### 1. Methods\nBoth papers study QA.\n"
        "### 2. Results\nRetrievalQA outperforms LongRAG and achieves the highest accuracy across benchmarks, "
        "making it superior to LongRAG."
    )
    mock_get_llm.return_value = mock_client

    assert has_ranking_claims(mock_client.generate.return_value) is True
    narrative = generate_comparison_narrative(matrix, warn)
    assert has_ranking_claims(narrative) is False
    assert "Comparability" in narrative


# ---------------------------------------------------------------------------
# Literature Review Grounding & Thematic Clustering
# ---------------------------------------------------------------------------


def test_thematic_clustering_groups_multiple_papers_into_same_theme():
    papers = [
        {"title": "ClinicalBERT: EHR Encoders", "abstract": "BERT trained on clinical electronic health records and medical notes."},
        {"title": "BioClinicalBERT: Medical Pretraining", "abstract": "Domain-specific clinical BERT pretrained on electronic health records."},
        {"title": "PointCloudNet: 3D LiDAR Segmentation", "abstract": "3D point cloud neural architecture for autonomous vehicle perception."},
    ]
    clusters = cluster_papers_thematically(papers, n_themes=2)
    assert len(clusters) == 2
    sizes = sorted(len(v) for v in clusters.values())
    assert sizes == [1, 2], f"Expected clusters of sizes [1, 2], got {sizes}: {list(clusters.keys())}"


@patch("modules.literature_review.get_llm_client")
def test_literature_review_strips_hallucinated_refs_and_enforces_draft_stamp(mock_get_llm, tmp_path):
    db, cid, pids = _seed_two_papers(tmp_path)

    # Simulate LLM injecting uncited claims and a fabricated paper reference
    mock_client = MagicMock()
    mock_client.generate.return_value = (
        "## 1. Introduction\nRecent QA research has exploded globally.\n\n"
        "## 2. Methodological Comparison\n"
        "LongRAG uses dual-perspective retrieval [LongRAG Framework, p. 3]. "
        "FakePaper2099 solves everything [FakePaper2099, p. 99].\n\n"
        "## 3. Research Gaps & Open Challenges\nTable parsing remains difficult.\n\n"
        "## 4. Conclusion\nOverall progress is promising."
    )
    mock_get_llm.return_value = mock_client

    draft = synthesize_literature_review(collection_id=cid, paper_ids=pids, db=db)
    md = review_to_markdown(draft)

    assert "DRAFT: verify against the source" in draft.disclaimer
    assert "DRAFT: verify against the source" in md
    assert "FakePaper2099" not in draft.methodological_comparison
    assert "FakePaper2099" not in md
    # Every substantive section carries grounding citation from real papers
    assert "p. " in draft.introduction
    assert "p. " in draft.methodological_comparison
    assert "p. " in draft.research_gaps
    assert "p. " in draft.conclusion
    assert len(draft.references) == 2


# ---------------------------------------------------------------------------
# Research Gaps Grounding & Accurate Counts
# ---------------------------------------------------------------------------


def test_research_gaps_report_exact_counts_pages_and_taxonomy_directions(tmp_path):
    db, cid, pids = _seed_two_papers(tmp_path)
    gaps = discover_research_gaps(collection_id=cid, paper_ids=pids, db=db)

    # Document Structure & Layout Intelligence matched both papers (freq == 2)
    doc_gap = next((g for g in gaps if "Document Structure" in g.gap_statement), None)
    assert doc_gap is not None
    assert doc_gap.frequency_count == 2
    assert "2 paper" in doc_gap.gap_statement.lower() or "2 papers" in doc_gap.rationale.lower()
    assert "p. 9" in doc_gap.gap_statement or "p. 9" in doc_gap.rationale

    # Evaluation Rigor matched 1 paper only - must NEVER claim "Multiple authors"
    eval_gap = next((g for g in gaps if "Evaluation Rigor" in g.gap_statement), None)
    assert eval_gap is not None
    assert eval_gap.frequency_count == 1
    assert "Multiple authors" not in eval_gap.gap_statement
    assert "1 paper" in eval_gap.gap_statement.lower()
    assert "p. 7" in eval_gap.gap_statement or "p. 7" in eval_gap.rationale
