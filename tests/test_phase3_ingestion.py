"""
Phase 3 TDD regression tests for ingestion quality fixes:
- D12: Section detection (strict heading regex, terminal References, chapter merging, confidence)
- D13: Bibliographic metadata extraction (DOIs, arXiv, conference venues, full multi-line authors, None/'Not found')
- D14: Table extraction hygiene (algorithm/image overlap rejection, rejected candidate inspection, audit script)
"""

from pathlib import Path

import pymupdf

from core.schemas import PaperMetadata, SectionSpan
from database.db_manager import DatabaseManager
from modules.metadata_extraction import MetadataExtractor
from modules.results_tables import (
    evaluate_table_candidate,
    extract_tables_from_pdf,
    get_paper_results_tables,
)
from modules.section_detection import classify_heading_line, detect_sections_from_pages

# ---------------------------------------------------------------------------
# D12: Section Detection Tests
# ---------------------------------------------------------------------------


def test_section_span_has_confidence_field():
    span = SectionSpan(section_name="Methodology", page_start=2, page_end=4)
    assert hasattr(span, "confidence")
    assert 0.0 <= span.confidence <= 1.0


def test_classify_heading_rejects_prose_and_table_headers():
    # Real false positives found on DB PDFs prior to D12 fix
    false_positives = [
        "error analysis for GPT-3.5. At least half of the time,",
        "Appendix A.6. More implementation details and",
        "results in Table 1.",
        "context window beyond 2 million tokens. CoRR,",
        "context may interfere with LLMs and hurt the",
        "method. Given a query Q and its corresponding document",
        'Experiments", "section_content": "The',
        "Experiments on three human-labeled realistic",
        "limitations by tackling questions from full PDFs of",
        "Model",
        "Method",
        "Summary",
        "Summary Context",
        "Summary Number",
        "Model Name",
        "Model Size",
        "Background Information:{global information}",
        "abstract VARCHAR, -- The abstract of this paper.",
    ]
    for line in false_positives:
        assert classify_heading_line(line) is None, f"False positive heading: {line!r}"


def test_detect_sections_terminal_references_rule():
    pages = [
        (1, "Awesome Paper Title\n\nAbstract\nWe propose X.\n\n1. Introduction\nIntro."),
        (2, "2. Methodology\nOur method details."),
        (3, "3. Experimental Results\nNumbers go up.\n\nReferences\n[1] Smith et al. CoRR.\nModel inference."),
        (4, "A. Appendix\nMethodology\nAdditional experimental details.\n[2] Jones. Related Work on QA."),
    ]
    spans = detect_sections_from_pages(pages)
    names = [s.section_name for s in spans]

    assert "References" in names
    ref_idx = names.index("References")
    # After References, only Appendix is allowed - never Methodology or Related Work
    after_ref = names[ref_idx + 1 :]
    assert all(n == "Appendix" for n in after_ref), f"Unexpected sections after References: {after_ref}"
    assert all(0.0 <= s.confidence <= 1.0 for s in spans)


def test_detect_sections_merges_numbered_subsections_into_parent():
    pages = [
        (1, "Abstract\nText.\n\n1. Introduction\nText."),
        (2, "3. Methodology\nMethod overview.\n3.1 Experimental Setup\nDetails inside section 3.\n3.2 Summary\nWrap up."),
        (3, "4. Results\nMain benchmark runs."),
        (4, "5. Conclusion\nDone.\n\nReferences\n[1] Ref."),
    ]
    spans = detect_sections_from_pages(pages)
    names = [s.section_name for s in spans]

    # Section 3 subsections (3.1, 3.2) stay merged into Methodology rather than flipping to Experiments/Conclusion
    assert names == ["Abstract", "Introduction", "Methodology", "Results", "Conclusion", "References"]


def test_detect_sections_handles_abstract_before_intro_and_closes_cleanly():
    # Two-column layout may dump Intro text before Abstract on page 1 if Abstract block followed later;
    # Abstract on page 1 must not land after Introduction starting on page 2+, and when Methodology opens p2
    # cleanly, Introduction should close on page 1.
    pages = [
        (1, "1. Introduction\nFirst col.\n\nAbstract\nPaper abstract."),
        (2, "2. Methodology\nFull method description."),
        (3, "References\n[1] Doe 2024."),
    ]
    spans = detect_sections_from_pages(pages)
    names = [s.section_name for s in spans]
    assert names.index("Abstract") < names.index("Introduction")
    intro = next(s for s in spans if s.section_name == "Introduction")
    assert intro.page_end == 1


# ---------------------------------------------------------------------------
# D13: Bibliographic Metadata Extraction Tests
# ---------------------------------------------------------------------------


def test_metadata_defaults_are_none_when_absent(tmp_path):
    meta = PaperMetadata()
    assert meta.authors is None
    assert meta.year is None
    assert meta.venue is None
    assert meta.doi is None

    # Create bare PDF containing only title + body without authors/DOI/year/venue
    pdf_path = tmp_path / "minimal.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 100), "A Bare Synthetic Study", fontsize=18)
    page.insert_text((72, 140), "Abstract", fontsize=12)
    page.insert_text((72, 160), "No bibliographic fields appear anywhere here.", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    extracted = MetadataExtractor(enable_online_enrichment=False).extract_metadata(str(pdf_path))
    assert extracted.authors is None
    assert extracted.year is None
    assert extracted.venue is None
    assert extracted.doi is None


def test_metadata_extracts_multiline_authors_venue_and_arxiv(tmp_path):
    pdf_path = tmp_path / "acl_style.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 50),
        "Findings of the Association for Computational Linguistics: ACL 2024, pages 100-112",
        fontsize=8,
    )
    page.insert_text((50, 100), "Benchmarking Long-Context Retrieval Systems", fontsize=16)
    page.insert_text((50, 130), "Alice Smith1,2,\u2217, Bob Jones1\u2020,", fontsize=11)
    page.insert_text((50, 146), "Carol Lee2, David Kim3,", fontsize=11)
    page.insert_text((50, 162), "Eva Chen1,4", fontsize=11)
    page.insert_text((50, 180), "1University of Nowhere  2Tech Institute", fontsize=9)
    page.insert_text((50, 210), "Abstract", fontsize=12)
    page.insert_text((50, 230), "We evaluate retrieval augmented models.", fontsize=10)
    page.insert_text((50, 800), "arXiv:2508.00579v3  [cs.CL]  2 Oct 2024", fontsize=8)
    doc.save(str(pdf_path))
    doc.close()

    extracted = MetadataExtractor(enable_online_enrichment=False).extract_metadata(str(pdf_path))
    assert extracted.authors is not None
    for name in ["Alice Smith", "Bob Jones", "Carol Lee", "David Kim", "Eva Chen"]:
        assert name in extracted.authors, f"Missing author {name} in {extracted.authors!r}"
    # No stray math asterisks or doubled commas
    assert ",," not in extracted.authors
    assert "\u2217" not in extracted.authors
    assert not extracted.authors.endswith(",")
    assert extracted.venue is not None
    assert "ACL 2024" in extracted.venue or "Computational Linguistics" in extracted.venue
    assert extracted.year == 2024
    assert extracted.doi is None


def test_ui_uses_not_found_instead_of_unknown_placeholders():
    upload_src = Path("pages/1_Paper_Upload.py").read_text(encoding="utf-8")
    analysis_src = Path("pages/2_Paper_Analysis.py").read_text(encoding="utf-8")
    for forbidden in ["Authors not detected", "Year unknown", "Venue not specified", "No DOI"]:
        assert forbidden not in upload_src
        assert forbidden not in analysis_src
    assert '"Not found"' in upload_src
    assert '"Not found"' in analysis_src


# ---------------------------------------------------------------------------
# D14: Table Extraction Hygiene & Audit Tests
# ---------------------------------------------------------------------------


def test_evaluate_candidate_rejects_algorithm_box_and_image_overlap():
    # Algorithm box false positive
    accepted_alg, reason_alg = evaluate_table_candidate(
        headers=["Col_1", "Algorithm 1: Header/Footer Removal Algorithm", "Col_3"],
        rows=[["1:", "Input: pages", ""], ["2:", "Output: clean", ""]],
    )
    assert accepted_alg is False
    assert "algorithm" in (reason_alg or "").lower()

    # Image overlap false positive (figure chart misdetected as a table grid)
    accepted_img, reason_img = evaluate_table_candidate(
        headers=["X", "Series A", "Series B"],
        rows=[["1", "10.2", "20.4"], ["2", "15.1", "22.0"]],
        bbox=(50.0, 100.0, 300.0, 260.0),
        image_bboxes=[(45.0, 95.0, 305.0, 265.0)],
    )
    assert accepted_img is False
    assert "image" in (reason_img or "").lower() or "figure" in (reason_img or "").lower()


def test_rejected_candidates_preserved_on_request_without_polluting_default(tmp_path):
    pdf_path = tmp_path / "tables_mix.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    # Draw an actual small 3x3 ruled table + an algorithm box on same page
    # Real table at top
    x0, y0 = 60, 100
    col_w = 100
    row_h = 24
    headers = ["Model", "EM", "F1"]
    data = [["BERT", "78.1", "82.4"], ["RoBERTa", "81.5", "85.0"]]
    grid = [headers] + data
    for r in range(len(grid) + 1):
        y = y0 + r * row_h
        page.draw_line((x0, y), (x0 + 3 * col_w, y))
    for c in range(4):
        x = x0 + c * col_w
        page.draw_line((x, y0), (x, y0 + 3 * row_h))
    page.insert_text((x0, y0 - 10), "Table 1: Main QA accuracy (%).", fontsize=10)
    for r_i, row in enumerate(grid):
        for c_i, val in enumerate(row):
            page.insert_text((x0 + c_i * col_w + 5, y0 + r_i * row_h + 16), val, fontsize=9)

    # Algorithm pseudocode box with horizontal rules
    ax0, ay0 = 60, 260
    alg_rows = [
        ["", "Algorithm 1: Filter Steps", ""],
        ["1:", "Initialize threshold T", ""],
        ["2:", "Return filtered list", ""],
    ]
    for r in range(len(alg_rows) + 1):
        y = ay0 + r * row_h
        page.draw_line((ax0, y), (ax0 + 3 * col_w, y))
    for c in range(4):
        x = ax0 + c * col_w
        page.draw_line((x, ay0), (x, ay0 + len(alg_rows) * row_h))
    for r_i, row in enumerate(alg_rows):
        for c_i, val in enumerate(row):
            if val:
                page.insert_text((ax0 + c_i * col_w + 5, ay0 + r_i * row_h + 16), val, fontsize=9)

    doc.save(str(pdf_path))
    doc.close()

    db = DatabaseManager(str(tmp_path / "test.db"))
    cid = db.create_collection("C1")
    pid = db.insert_paper(cid, "hash_t", "tables_mix.pdf", str(pdf_path), "Tables Mix", n_pages=1)

    rejected_list = []
    accepted = extract_tables_from_pdf(str(pdf_path), pid, db=db, rejected_out=rejected_list)
    assert len(accepted) >= 1
    assert any(t["is_accepted"] is False for t in rejected_list)

    # Default DB retrieval only returns accepted tables
    default_tables = get_paper_results_tables(pid, db)
    assert all(t["is_accepted"] for t in default_tables)
    assert len(default_tables) == len(accepted)

    # include_rejected=True surfaces rejected candidates for debug inspection
    all_tables = get_paper_results_tables(pid, db, include_rejected=True)
    assert len(all_tables) >= len(default_tables) + 1
    assert any(not t["is_accepted"] for t in all_tables)


def test_audit_tables_script_generates_pngs_and_summary(tmp_path):
    from scripts.audit_tables import run_table_audit

    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    x0, y0, col_w, row_h = 60, 100, 100, 24
    grid = [["Model", "Score"], ["Base", "72.0"], ["Ours", "84.5"]]
    for r in range(len(grid) + 1):
        page.draw_line((x0, y0 + r * row_h), (x0 + 2 * col_w, y0 + r * row_h))
    for c in range(3):
        page.draw_line((x0 + c * col_w, y0), (x0 + c * col_w, y0 + 3 * row_h))
    page.insert_text((x0, y0 - 10), "Table 1: Score summary.", fontsize=10)
    for r_i, row in enumerate(grid):
        for c_i, val in enumerate(row):
            page.insert_text((x0 + c_i * col_w + 5, y0 + r_i * row_h + 16), val, fontsize=9)
    doc.save(str(pdf_path))
    doc.close()

    out_dir = tmp_path / "audit_out"
    report = run_table_audit([str(pdf_path)], out_dir=str(out_dir))
    assert len(report["papers"]) == 1
    assert report["papers"][0]["kept"] >= 1
    assert (out_dir / "summary.md").exists()
    assert any(out_dir.rglob("*.png"))
