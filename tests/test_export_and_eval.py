"""
Tests for Phase 8: Multi-Format Document Export and Evaluation Metrics.
"""

import io
import math
import os

from evaluation.eval_retrieval import compute_dcg, compute_ndcg, is_chunk_relevant
from modules.export import (
    export_bibtex_file,
    export_to_docx,
    export_to_markdown,
    export_to_pdf,
)


def test_markdown_and_bibtex_export():
    papers = [
        {
            "title": "ClinicalBERT",
            "authors": "Emily Alsentzer and John Murphy",
            "year": 2019,
            "venue": "Clinical NLP Workshop",
            "doi": "10.18653/v1/W19-1909",
        }
    ]

    # Markdown export
    md = export_to_markdown(
        title="Literature Analysis",
        content="This report synthesizes medical transformer findings.",
        references=["[1] E. Alsentzer, ClinicalBERT, 2019."],
    )
    assert "# Literature Analysis" in md
    assert "This report synthesizes" in md
    assert "[1] E. Alsentzer" in md

    # BibTeX export
    bib = export_bibtex_file(papers)
    assert "@article{alsentzer2019" in bib
    assert "title     = {ClinicalBERT}" in bib
    assert "doi       = {10.18653/v1/W19-1909}" in bib


def test_docx_export():
    sections = [
        {"title": "1. Introduction", "content": "Introductory overview of deep learning.\n- Point 1\n- Point 2"},
        {"title": "2. Comparative Study", "content": "> Quoted comparative trade-off observation."},
    ]
    table = [
        ["Model", "Accuracy", "Metric"],
        ["ClinicalBERT", "88.4%", "Macro F1"],
    ]

    docx_stream = export_to_docx(
        title="Comparative Report",
        sections=sections,
        table_data=table,
        references=["[1] Reference entry."],
        disclaimer="AI-generated draft for testing.",
    )
    assert isinstance(docx_stream, io.BytesIO)
    assert docx_stream.getbuffer().nbytes > 1000


def test_pdf_export():
    sections = [
        {"title": "1. Introduction", "content": "Overview text for PDF compilation."},
        {"title": "2. Results Summary", "content": "- Bullet item 1\n- Bullet item 2"},
    ]
    pdf_stream = export_to_pdf(
        title="Evaluation Report",
        sections=sections,
        references=["[1] Reference entry."],
        disclaimer="AI-generated draft.",
    )
    assert isinstance(pdf_stream, io.BytesIO)
    pdf_bytes = pdf_stream.getvalue()
    assert pdf_bytes.startswith(b"%PDF-")


def test_retrieval_evaluation_math():
    # Test DCG and nDCG
    relevances = [1, 0, 1]
    dcg = compute_dcg(relevances, k=3)
    expected_dcg = (1.0 / math.log2(2)) + (0.0 / math.log2(3)) + (1.0 / math.log2(4))
    assert math.isclose(dcg, expected_dcg, rel_tol=1e-3)

    ndcg = compute_ndcg(relevances, k=3)
    assert 0.0 < ndcg <= 1.0

    # Perfect ranking nDCG should be 1.0
    perfect_ndcg = compute_ndcg([1, 1, 0], k=3)
    assert math.isclose(perfect_ndcg, 1.0, rel_tol=1e-3)

    # Empty ranking nDCG should be 0.0
    zero_ndcg = compute_ndcg([0, 0, 0], k=3)
    assert zero_ndcg == 0.0

    # Relevance keyword matcher
    text = "ClinicalBERT is evaluated on MIMIC-III diagnostic codes."
    assert is_chunk_relevant(text, ["mimic", "clinical"]) is True
    assert is_chunk_relevant(text, ["quantum", "astronomy"]) is False


def test_evaluation_suite_run(tmp_path):
    from core.schemas import ExtractedField, PageSchema
    from database.db_manager import DatabaseManager
    from evaluation.report import run_evaluation_suite

    out_path = tmp_path / "smoke_out.md"
    db = DatabaseManager(str(tmp_path / "eval_suite.db"))
    cid = db.create_collection("SmokeCol")
    pid = db.insert_paper(cid, "h_s1", "paper_1_medical_nlp.pdf", "paper_1_medical_nlp.pdf", "ClinicalBERT", n_pages=2)
    db.update_paper_status(pid, "ready")
    db.insert_pages(pid, [PageSchema(paper_id=pid, page_number=1, text="We evaluate ClinicalBERT on MIMIC-III clinical text.")])
    db.insert_chunks([
        {"id": "chk_s1", "paper_id": pid, "chunk_index": 0, "page_start": 1, "page_end": 1, "section_name": "Methodology", "text": "ClinicalBERT evaluated on MIMIC-III diagnostic dataset.", "token_count": 10},
        {"id": "chk_s2", "paper_id": pid, "chunk_index": 1, "page_start": 2, "page_end": 2, "section_name": "Limitations", "text": "Computational cost and GPU memory bottleneck.", "token_count": 10},
    ])
    db.insert_or_update_extraction(
        pid, ExtractedField(field_name="datasets", value="MIMIC-III", evidence_quote="MIMIC-III", page=1, verified=True, user_override=True)
    )

    results = run_evaluation_suite(
        output_path=str(out_path),
        allow_fallback=True,
        db_path=str(tmp_path / "eval_suite.db"),
        index_dir=str(tmp_path / "idx"),
    )
    assert "retrieval" in results
    assert "extraction" in results
    assert "rag" in results
    assert out_path.exists()


def test_generate_label_template(tmp_path):
    from evaluation.generate_label_template import (
        generate_paper_json_template,
        generate_paper_markdown_sheet,
        generate_templates_for_paper_path,
    )

    out_dir = str(tmp_path)
    md_file = generate_paper_markdown_sheet(
        filename="test_paper.pdf",
        title="Test Paper Title",
        authors="Test Author",
        num_pages=3,
        detected_sections=["Introduction", "Methodology"],
        output_dir=out_dir,
    )
    assert os.path.exists(md_file)
    with open(md_file, "r", encoding="utf-8") as f:
        content = f.read()
    assert "Test Paper Title" in content
    assert "2.1 Objective" in content

    json_file = generate_paper_json_template("test_paper.pdf", output_dir=out_dir)
    assert os.path.exists(json_file)

    pdf_path = "tests/fixtures/paper_1_medical_nlp.pdf"
    if os.path.exists(pdf_path):
        res = generate_templates_for_paper_path(pdf_path, output_dir=out_dir)
        assert os.path.exists(res["markdown"])
        assert os.path.exists(res["json"])

