"""
Phase 1 TDD regression tests reproducing defects D3, D4, D5, D6, D7, and D11.
"""

import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

from core.schemas import ExtractedField, PageSchema, SearchResult, StructuredPaperExtraction
from database.db_manager import DBManager
from modules.citation_verifier import verify_claims
from modules.rag_pipeline import answer_research_question, format_grounding_documents
from modules.research_extraction import (
    extract_paper_components,
    rule_based_fallback_extraction,
    verify_quote_against_page,
)


@pytest.fixture
def isolated_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    db = DBManager(db_path=db_path)
    yield db
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# D3: Strict quote verification tests
# ---------------------------------------------------------------------------


def test_d3_shuffled_word_hallucination_rejected():
    """Shuffled words taken verbatim from the page must NOT verify."""
    page_text = (
        "ClinicalBERT adapts the Transformer encoder to de-identified clinical notes "
        "in MIMIC-III and attains 88.4% Macro F1 on readmission prediction."
    )
    shuffled = "MIMIC-III prediction ClinicalBERT 88.4% notes Transformer attains encoder clinical"
    assert verify_quote_against_page(shuffled, page_text) is False


def test_d3_hyphenation_ligature_smartquotes_verified():
    """Real quote with line-break hyphenation, ligatures, and smart quotes verifies."""
    page_text = (
        "We propose an “eﬀective” archi-\ntecture that improves ﬂexibility across "
        "clinical evaluation benchmarks with minimal computational overhead."
    )
    quote = 'We propose an "effective" architecture that improves flexibility across clinical evaluation benchmarks'
    assert verify_quote_against_page(quote, page_text) is True


def test_d3_short_quote_under_6_tokens_rejected():
    """Short quotes with fewer than 6 tokens must be rejected."""
    page_text = "Our proposed ClinicalBERT model achieves strong Macro F1 accuracy."
    assert verify_quote_against_page("ClinicalBERT model achieves", page_text) is False


def test_d3_empty_quote_with_value_is_unverified_and_page_corrected(isolated_db):
    """
    Value present + empty quote -> verified=False ('No supporting quote').
    Value == 'Not stated in paper' -> verified=False ('Not stated').
    Quote on wrong page -> page corrected and logged.
    """
    cid = isolated_db.create_collection("D3 Collection")
    pid = isolated_db.insert_paper(cid, "h_d3", "d3.pdf", "d3.pdf", "D3 Paper", n_pages=2)
    isolated_db.insert_pages(
        pid,
        [
            PageSchema(page_number=1, text="Page one introduces the clinical language modeling objective in detail."),
            PageSchema(page_number=2, text="Page two reports that ClinicalBERT achieves 88.4% Macro F1 on the MIMIC-III benchmark."),
        ],
    )

    mock_struct = StructuredPaperExtraction(
        objective=ExtractedField(
            field_name="objective",
            value="Clinical language modeling",
            evidence_quote="",  # Empty quote!
            page=1,
            confidence=0.9,
            source_section="Abstract",
        ),
        abstract=ExtractedField(
            field_name="abstract",
            value="Not stated in paper",
            evidence_quote="",
            page=0,
            confidence=0.5,
            source_section="Abstract",
        ),
        methodology=ExtractedField(
            field_name="methodology",
            value="Not stated in paper",
            evidence_quote="",
            page=0,
            confidence=0.5,
            source_section="Methodology",
        ),
        datasets=ExtractedField(
            field_name="datasets",
            value="MIMIC-III",
            evidence_quote="ClinicalBERT achieves 88.4% Macro F1 on the MIMIC-III benchmark",
            page=1,  # Wrong page; actual quote is on page 2
            confidence=0.95,
            source_section="Results",
        ),
        algorithms=ExtractedField(field_name="algorithms", value="Not stated in paper", evidence_quote="", page=0),
        metrics=ExtractedField(field_name="metrics", value="Not stated in paper", evidence_quote="", page=0),
        results=ExtractedField(field_name="results", value="Not stated in paper", evidence_quote="", page=0),
        limitations=ExtractedField(field_name="limitations", value="Not stated in paper", evidence_quote="", page=0),
        future_work=ExtractedField(field_name="future_work", value="Not stated in paper", evidence_quote="", page=0),
    )

    mock_client = MagicMock()
    mock_client.generate_structured.return_value = mock_struct

    with patch("modules.research_extraction.get_llm_client", return_value=mock_client):
        res = extract_paper_components(pid, isolated_db, force_refresh=True)

    # Real value with empty quote must NOT be verified
    assert res["objective"].verified is False
    # Not stated in paper must NOT be marked verified
    assert res["abstract"].verified is False
    # Quote on wrong page must be relocated to page 2 and marked verified
    assert res["datasets"].page == 2
    assert res["datasets"].verified is True


# ---------------------------------------------------------------------------
# D4: Insufficient-evidence relevance gate & JSON envelope
# ---------------------------------------------------------------------------


def test_d4_relevance_gate_refuses_without_calling_llm(isolated_db):
    """When best rerank and dense scores are below thresholds, refuse without invoking LLM."""
    cid = isolated_db.create_collection("D4 Collection")
    pid = isolated_db.insert_paper(cid, "h_d4", "d4.pdf", "d4.pdf", "Medical NLP", n_pages=1)

    low_chunks = [
        SearchResult(
            chunk_id="c_low",
            paper_id=pid,
            paper_title="Medical NLP",
            section_name="Abstract",
            page_start=1,
            page_end=1,
            text="We study electronic health records with transformers.",
            dense_score=0.12,
            rerank_score=-8.5,
        )
    ]

    mock_client = MagicMock()
    with patch("modules.rag_pipeline.hybrid_search", return_value=low_chunks), patch(
        "modules.rag_pipeline.get_llm_client", return_value=mock_client
    ):
        resp = answer_research_question(
            query="What quantum annealing qubit topology was used?",
            collection_id=cid,
            db=isolated_db,
        )

    assert resp.insufficient_evidence is True
    assert "do not contain sufficient evidence" in resp.answer.lower()
    mock_client.generate.assert_not_called()
    mock_client.generate_structured.assert_not_called()


# ---------------------------------------------------------------------------
# D5: Sentence-level + numeric + no-cross-paper fallback claim verification
# ---------------------------------------------------------------------------


def test_d5_wrong_number_and_wrong_paper_rejected():
    """Wrong numeric value or invalid/wrong cited paper must fail verification."""
    chunks = [
        SearchResult(
            chunk_id="c1",
            paper_id="pid_1",
            paper_title="Paper One",
            section_name="Results",
            page_start=4,
            page_end=4,
            text="Our method achieves 81.4% accuracy on HotpotQA and 72.0% on 2WikiMQA.",
        )
    ]
    paper_map = {1: "pid_1", 2: "pid_2"}

    # Wrong number: 91.4% vs 81.4%
    wrong_num_claim = "The method achieves 91.4% accuracy on HotpotQA [Paper 1, p. 4]."
    v_num = verify_claims([wrong_num_claim], chunks, paper_map)
    assert v_num[0].is_supported is False
    assert v_num[0].support_level == "unsupported"

    # Wrong paper: [Paper 2, p. 4] is not in retrieved chunks (no fallback to Paper 1!)
    wrong_paper_claim = "The method achieves 81.4% accuracy on HotpotQA [Paper 2, p. 4]."
    v_paper = verify_claims([wrong_paper_claim], chunks, paper_map)
    assert v_paper[0].is_supported is False
    assert v_paper[0].citation_invalid is True

    # Correct paraphrase on sentence
    ok_claim = "Their approach reaches 81.4% accuracy on HotpotQA [Paper 1, p. 4]."
    v_ok = verify_claims([ok_claim], chunks, paper_map)
    assert v_ok[0].is_supported is True


# ---------------------------------------------------------------------------
# D6: Fallback generation_mode and non-constant confidence
# ---------------------------------------------------------------------------


def test_d6_fallback_generation_mode_and_non_constant_confidence(isolated_db):
    """Fallback extraction/RAG must report generation_mode='extractive_fallback' and varying confidence."""
    cid = isolated_db.create_collection("D6 Collection")
    pid = isolated_db.insert_paper(cid, "h_d6", "d6.pdf", "d6.pdf", "Fallback Paper", n_pages=1)
    p1 = (
        "Abstract: We propose BioTransformer for biomedical text classification. "
        "Results: Our model achieves 89.2% F1 score on ChemProt. "
        "Limitations: High GPU memory usage limits batch size."
    )
    isolated_db.insert_pages(pid, [PageSchema(page_number=1, text=p1)])
    isolated_db.insert_chunks(
        [
            {
                "id": "c_d6",
                "paper_id": pid,
                "chunk_index": 0,
                "page_start": 1,
                "page_end": 1,
                "section_name": "Results",
                "text": p1,
                "token_count": 30,
            }
        ]
    )

    fb = rule_based_fallback_extraction(pid, isolated_db)
    assert fb["results"].generation_mode == "extractive_fallback"
    assert fb["datasets"].generation_mode == "extractive_fallback"
    # Confidence must vary between found vs absent fields and not be constant 0.85 for all found fields
    assert fb["results"].confidence != fb["datasets"].confidence


def test_d6_report_aborts_without_allow_fallback(tmp_path):
    """evaluation/report.py must abort if LLM health check fails unless --allow-fallback is set."""
    from evaluation.report import run_evaluation_suite

    bad_client = MagicMock()
    bad_client.health_check.return_value = (False, "Missing API key")

    with patch("evaluation.report.get_llm_client", return_value=bad_client):
        with pytest.raises(RuntimeError):
            run_evaluation_suite(output_path=str(tmp_path / "RESULTS.md"), allow_fallback=False)


# ---------------------------------------------------------------------------
# D7: Deleting paper rebuilds FAISS + BM25 and prevents stale hits
# ---------------------------------------------------------------------------


def test_d7_delete_paper_removes_from_faiss_and_bm25(isolated_db, tmp_path):
    """Deleted paper must never appear in search; re-upload must not duplicate vectors."""
    from modules.hybrid_search import HybridSearchEngine
    from modules.semantic_search import SemanticSearchEngine

    cid = isolated_db.create_collection("D7 Collection")
    sem = SemanticSearchEngine(index_dir=str(tmp_path / "indexes"))
    engine = HybridSearchEngine(semantic_engine=sem)

    pid1 = isolated_db.insert_paper(cid, "h1", "p1.pdf", "p1.pdf", "UniqueQuantumPaper", n_pages=1)
    c1 = [
        {
            "id": "chk_q1",
            "paper_id": pid1,
            "paper_title": "UniqueQuantumPaper",
            "chunk_index": 0,
            "page_start": 1,
            "page_end": 1,
            "section_name": "Abstract",
            "text": "UniqueQuantumXylophone entanglement architecture achieves 99% fidelity.",
            "token_count": 10,
        }
    ]
    isolated_db.insert_chunks(c1)
    sem.index_chunks(cid, c1)
    engine.bm25_engine.index_chunks(cid, c1)

    hits_before = engine.search(cid, "UniqueQuantumXylophone fidelity", top_k=5, enable_reranker=False)
    assert any(h.paper_id == pid1 for h in hits_before)

    # Delete paper with index cleanup
    assert isolated_db.delete_paper(pid1, index_dir=str(tmp_path / "indexes")) is True

    hits_after = engine.search(cid, "UniqueQuantumXylophone fidelity", top_k=5, enable_reranker=False)
    assert all(h.paper_id != pid1 for h in hits_after)
    assert len(hits_after) == 0

    # Re-upload works with no duplicate vectors
    pid2 = isolated_db.insert_paper(cid, "h1", "p1.pdf", "p1.pdf", "UniqueQuantumPaper", n_pages=1)
    c2 = [{**c1[0], "id": "chk_q2", "paper_id": pid2}]
    isolated_db.insert_chunks(c2)
    sem.index_chunks(cid, c2)
    engine.bm25_engine.index_chunks(cid, c2)

    hits_reupload = engine.search(cid, "UniqueQuantumXylophone fidelity", top_k=5, enable_reranker=False)
    assert len(hits_reupload) == 1
    assert hits_reupload[0].paper_id == pid2
    idx_loaded, meta_loaded = sem._load_or_create(cid)
    assert idx_loaded.ntotal == len(meta_loaded) == 1


# ---------------------------------------------------------------------------
# D11: Stable collection paper numbers across turns
# ---------------------------------------------------------------------------


def test_d4_json_envelope_unanswerable_triggers_insufficient(isolated_db):
    """LLM returning JSON envelope answerable=False must set insufficient_evidence=True."""
    from core.schemas import RAGAnswerEnvelope

    cid = isolated_db.create_collection("D4 Env")
    pid = isolated_db.insert_paper(cid, "h_env", "env.pdf", "env.pdf", "Env Paper", n_pages=1)
    high_chunks = [
        SearchResult(
            chunk_id="c_hi",
            paper_id=pid,
            paper_title="Env Paper",
            section_name="Results",
            page_start=1,
            page_end=1,
            text="We evaluate BERT on SST-2 with 91.2% accuracy.",
            dense_score=0.72,
            rerank_score=3.5,
        )
    ]
    mock_client = MagicMock()
    mock_client.generate_structured.return_value = RAGAnswerEnvelope(
        answerable=False,
        answer="",
        missing="Batch size is not reported in the excerpts.",
    )
    with patch("modules.rag_pipeline.hybrid_search", return_value=high_chunks), patch(
        "modules.rag_pipeline.get_llm_client", return_value=mock_client
    ):
        resp = answer_research_question("What batch size was used?", cid, db=isolated_db)

    assert resp.insufficient_evidence is True
    assert resp.generation_mode == "llm"
    assert "do not contain sufficient evidence" in resp.answer.lower()
    assert "batch size" in resp.answer.lower()


def test_d5_nli_degrades_gracefully_when_unavailable():
    """Enabling NLI verifier when model cannot load degrades gracefully with note."""
    import modules.citation_verifier as cv
    from core.config import settings

    chunks = [
        SearchResult(
            chunk_id="c1",
            paper_id="pid_1",
            paper_title="Paper One",
            section_name="Results",
            page_start=2,
            page_end=2,
            text="Our framework attains 88.4% Macro F1 on MIMIC-III.",
        )
    ]
    paper_map = {1: "pid_1"}
    orig_flag = settings.enable_nli_verifier
    orig_model, orig_err = cv._nli_model, cv._nli_load_error
    try:
        settings.enable_nli_verifier = True
        cv._nli_model = None
        cv._nli_load_error = None
        with patch("sentence_transformers.CrossEncoder", side_effect=RuntimeError("offline")):
            res = cv.verify_claims(
                ["Our framework attains 88.4% Macro F1 on MIMIC-III [Paper 1, p. 2]."],
                chunks,
                paper_map,
            )
        assert res[0].is_supported is True
        assert "nli verifier unavailable" in (res[0].reason or "").lower()
    finally:
        settings.enable_nli_verifier = orig_flag
        cv._nli_model = orig_model
        cv._nli_load_error = orig_err


def test_d11_stable_paper_numbers_across_turns(isolated_db):
    """Paper numbers must stay fixed per collection regardless of chunk rank order."""
    cid = isolated_db.create_collection("D11 Collection")
    pid1 = isolated_db.insert_paper(cid, "h_p1", "p1.pdf", "p1.pdf", "First Uploaded Paper", n_pages=1)
    pid2 = isolated_db.insert_paper(cid, "h_p2", "p2.pdf", "p2.pdf", "Second Uploaded Paper", n_pages=1)

    c_p1 = SearchResult(
        chunk_id="c1", paper_id=pid1, paper_title="First Uploaded Paper",
        section_name="Abstract", page_start=1, page_end=1, text="First paper content.",
    )
    c_p2 = SearchResult(
        chunk_id="c2", paper_id=pid2, paper_title="Second Uploaded Paper",
        section_name="Abstract", page_start=1, page_end=1, text="Second paper content.",
    )

    _, map_turn1, _ = format_grounding_documents([c_p1, c_p2], collection_id=cid, db=isolated_db)
    _, map_turn2, _ = format_grounding_documents([c_p2, c_p1], collection_id=cid, db=isolated_db)

    assert map_turn1 == map_turn2
    assert map_turn1[1] == pid1
    assert map_turn1[2] == pid2
