r"""
Visual table extraction audit script for ResearchLens AI.
Renders annotated PDF pages showing accepted tables in green and rejected
candidates in red, writing per-paper counts and links into summary.md.

Usage:
    .\venv\Scripts\python.exe scripts/audit_tables.py
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pymupdf

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from modules.results_tables import extract_tables_from_pdf


def run_table_audit(
    pdf_paths: Sequence[str],
    out_dir: str = "docs/table_audit",
    dpi: int = 120,
) -> Dict[str, Any]:
    """
    Runs table extraction + rejection tracking on each PDF and renders annotated page PNGs.
    Green boxes denote accepted tables; red boxes denote rejected candidates.
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    md_lines: List[str] = [
        "# Table Extraction Audit",
        "",
        "> Rendered automatically by `scripts/audit_tables.py`. Green = kept, Red = rejected.",
        "> Precision on real tables: **TODO(human)** (manual verification against rendered page PNGs required).",
        "",
        "| Paper | Kept | Rejected | Annotated Pages |",
        "| --- | ---: | ---: | --- |",
    ]

    for pdf_str in pdf_paths:
        pdf_path = Path(pdf_str)
        if not pdf_path.exists():
            continue

        rejected: List[Dict[str, Any]] = []
        accepted = extract_tables_from_pdf(
            str(pdf_path), paper_id=pdf_path.stem, db=None, rejected_out=rejected
        )

        # Group candidates by page number
        by_page: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        for tab in accepted:
            pno = int(tab.get("page_number", 1))
            by_page.setdefault(pno, {"kept": [], "rejected": []})["kept"].append(tab)
        for tab in rejected:
            pno = int(tab.get("page_number", 1))
            by_page.setdefault(pno, {"kept": [], "rejected": []})["rejected"].append(tab)

        paper_slug = pdf_path.stem.replace(" ", "_")[:40]
        paper_dir = out_root / paper_slug
        paper_dir.mkdir(parents=True, exist_ok=True)

        rendered_pngs: List[str] = []
        doc = pymupdf.open(str(pdf_path))
        try:
            for pno, groups in sorted(by_page.items()):
                if not (1 <= pno <= len(doc)):
                    continue
                page = doc[pno - 1]
                for idx, tab in enumerate(groups["kept"], 1):
                    bbox = (tab.get("raw_table") or {}).get("bbox")
                    if bbox:
                        rect = pymupdf.Rect(bbox)
                        page.draw_rect(rect, color=(0.0, 0.65, 0.0), width=2.0)
                        label = f"KEPT #{idx}: {tab.get('classification', 'table')}"
                        page.insert_text(
                            (rect.x0, max(12.0, rect.y0 - 4.0)),
                            label,
                            fontsize=8,
                            color=(0.0, 0.55, 0.0),
                        )
                for idx, tab in enumerate(groups["rejected"], 1):
                    bbox = (tab.get("raw_table") or {}).get("bbox")
                    if bbox:
                        rect = pymupdf.Rect(bbox)
                        page.draw_rect(rect, color=(0.85, 0.1, 0.1), width=2.0)
                        reason = str(tab.get("rejection_reason") or "rejected")[:45]
                        page.insert_text(
                            (rect.x0, min(page.rect.height - 6.0, rect.y1 + 9.0)),
                            f"REJECTED #{idx}: {reason}",
                            fontsize=8,
                            color=(0.85, 0.1, 0.1),
                        )

                png_name = f"page_{pno:02d}.png"
                pix = page.get_pixmap(dpi=dpi)
                pix.save(str(paper_dir / png_name))
                rendered_pngs.append(f"{paper_slug}/{png_name}")
        finally:
            doc.close()

        row_info = {
            "paper": pdf_path.name,
            "kept": len(accepted),
            "rejected": len(rejected),
            "pages": rendered_pngs,
            "rejected_reasons": [r.get("rejection_reason") for r in rejected],
        }
        summary_rows.append(row_info)
        md_lines.append(
            f"| `{pdf_path.name}` | {len(accepted)} | {len(rejected)} | {len(rendered_pngs)} PNG(s) |"
        )

    md_lines.extend(["", "## Rejection Details", ""])
    for row_info in summary_rows:
        md_lines.append(
            f"- **{row_info['paper']}**: kept={row_info['kept']}, rejected={row_info['rejected']}"
        )
        for reason in row_info["rejected_reasons"]:
            md_lines.append(f"  - rejected: `{reason}`")

    (out_root / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {"papers": summary_rows, "out_dir": str(out_root)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ResearchLens PDF table extraction.")
    parser.add_argument(
        "--input-dir",
        default="data/uploaded_papers/default-collection",
        help="Directory containing PDF files to audit.",
    )
    parser.add_argument(
        "--out-dir",
        default="docs/table_audit",
        help="Output directory for annotated PNGs and summary.md.",
    )
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    pdfs = sorted(
        str(p)
        for p in in_dir.glob("*.pdf")
        if not p.name.endswith("_paper_1_medical_nlp.pdf")
        and not p.name.endswith("_paper_2_citation_gnn.pdf")
        and not p.name.endswith("_paper_3_hybrid_ir.pdf")
    )
    report = run_table_audit(pdfs, out_dir=args.out_dir)
    for item in report["papers"]:
        print(f"{item['paper']}: kept={item['kept']}, rejected={item['rejected']}")
    print(f"Summary written to {Path(args.out_dir) / 'summary.md'}")


if __name__ == "__main__":
    main()
