"""End-to-end backend integration tests for merged ResearchLens AI (ResearchMind backend)."""

from __future__ import annotations

from pathlib import Path

from researchmind.analysis import (
    build_comparison_matrix,
    check_comparability,
    compute_paper_similarity_matrix,
    discover_research_gaps,
    extract_paper_components,
    extract_paper_keywords,
    generate_comparison_narrative,
    get_paper_results_tables,
    matrix_to_dataframe,
    matrix_to_markdown,
    review_to_markdown,
    synthesize_literature_review,
)
from researchmind.config import Settings
from researchmind.db import DBManager
from researchmind.export import export_bibtex_file, export_to_docx, export_to_pdf
from researchmind.ingest import process_single_pdf
from researchmind.rag import answer_research_question
from researchmind.search import (
    BM25SearchEngine,
    CrossEncoderReranker,
    HybridSearchEngine,
    SemanticSearchEngine,
)
from tests.fixtures.create_sample_pdfs import generate_all_sample_pdfs


def test_full_pipeline_offline(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("RESEARCHMIND_DATA_DIR", str(tmp_path))

    db = DBManager(tmp_path / "test.db")
    cfg = Settings(google_api_key="")

    # Workspace creation and duplicate-safe handling
    cid1 = db.create_collection("ML Survey", "Benchmark papers")
    cid2 = db.create_collection("ml survey", "Duplicate case test")
    assert cid1 == cid2
    assert len(db.list_collections()) == 1

    # Generate and ingest the 3 sample academic PDFs
    fixtures_dir = tmp_path / "fixtures"
    generate_all_sample_pdfs(str(fixtures_dir))
    pdfs = sorted(fixtures_dir.glob("*.pdf"))
    assert len(pdfs) == 3

    for pdf in pdfs:
        ok, msg = process_single_pdf(pdf.read_bytes(), pdf.name, cid1, db=db, cfg=cfg)
        assert ok, msg

    # Duplicate upload detection
    ok_dup, dup_msg = process_single_pdf(pdfs[0].read_bytes(), pdfs[0].name, cid1, db=db, cfg=cfg)
    assert not ok_dup
    assert "Duplicate SHA-256" in dup_msg

    stats = db.get_collection_stats(cid1)
    assert stats["papers_count"] == 3
    assert stats["chunks_count"] > 0
    assert stats["keywords_count"] > 0
    assert stats["extractions_count"] > 0

    papers = db.list_papers(cid1)
    pids = [p["id"] for p in papers]

    # Components + override preservation + tables + keywords
    ext = extract_paper_components(pids[0], db=db, force_refresh=False)
    assert "objective" in ext and "limitations" in ext
    db.update_user_override(pids[0], "objective", "Custom verified objective", 1)
    ext_after = extract_paper_components(pids[0], db=db, force_refresh=False)
    assert ext_after["objective"].user_override is True
    assert ext_after["objective"].value == "Custom verified objective"

    kws = extract_paper_keywords(pids[0], db=db, top_n=10)
    assert len(kws) > 0
    _ = get_paper_results_tables(pids[0], db=db)

    # All search modes
    bm25 = BM25SearchEngine(db)
    sem = SemanticSearchEngine(db)
    rerank = CrossEncoderReranker()
    hyb = HybridSearchEngine(sem, bm25, rerank, db=db)
    assert len(bm25.search(cid1, "attention accuracy", top_k=3)) > 0
    assert len(sem.search(cid1, "attention accuracy", top_k=3)) > 0
    assert len(hyb.search(cid1, "attention accuracy", top_k=3, enable_reranker=False)) > 0
    assert len(hyb.search(cid1, "attention accuracy", top_k=3, enable_reranker=True)) > 0

    # Grounded RAG QA (hits + empty check)
    sess_id = db.create_chat_session(cid1, "Test Session")
    db.insert_chat_message(sess_id, "user", "What datasets are evaluated?")
    rag = answer_research_question("What datasets are evaluated?", cid1, db=db, cfg=cfg)
    assert rag.citations
    assert rag.verifications

    empty_col = db.create_collection("Empty Workspace")
    rag_empty = answer_research_question("Anything?", empty_col, db=db, cfg=cfg)
    assert rag_empty.insufficient_evidence is True

    # Comparison, Review, Gaps, Similarity & Multi-format Exports
    matrix = build_comparison_matrix(pids, db=db)
    warning = check_comparability(matrix)
    df = matrix_to_dataframe(matrix)
    assert not df.empty
    narrative = generate_comparison_narrative(matrix, warning)
    assert "Methodological" in narrative or len(narrative) > 20
    assert len(matrix_to_markdown(matrix, warning, narrative)) > 50

    draft = synthesize_literature_review(cid1, db=db, ref_style="bibtex")
    assert "@article{" in "\n".join(draft.references)
    assert len(review_to_markdown(draft)) > 50

    gaps = discover_research_gaps(cid1, db=db)
    assert len(gaps) > 0

    sim = compute_paper_similarity_matrix(papers, db=db)
    assert sim.shape == (3, 3)

    docx_bytes = export_to_docx("Test Export", [{"title": "Intro", "content": "Hello **world**"}], references=["Ref 1"]).getvalue()
    assert docx_bytes.startswith(b"PK")
    pdf_bytes = export_to_pdf("Test Export", [{"title": "Intro", "content": "Hello world"}], references=["Ref 1"]).getvalue()
    assert pdf_bytes.startswith(b"%PDF-")
    bib_text = export_bibtex_file(papers)
    assert "@article{" in bib_text
