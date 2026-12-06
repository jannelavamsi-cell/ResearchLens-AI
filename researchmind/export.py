"""Document exporters ported from ResearchMind: Markdown, HTML, DOCX, PDF (via PyMuPDF), and BibTeX."""

from __future__ import annotations

import io
import re
from typing import Any


def review_to_markdown(title: str, sections: dict[str, dict[str, Any]]) -> str:
    """Export sectioned review dict to Markdown."""
    out = [f"# {title}\n"]
    for sec in sections.values():
        out.append(f"## {sec['title']}\n\n{sec['content'].strip()}\n")
    return "\n".join(out)


def _add_runs(par, text: str) -> None:
    for part in re.split(r"(\*\*[^*]+\*\*)", text):
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part:
            par.add_run(part)


def export_to_docx(
    title: str,
    sections: list[dict[str, Any]],
    table_data: list[list[str]] | None = None,
    references: list[str] | None = None,
    disclaimer: str = "",
) -> io.BytesIO:
    """Compile sections, optional matrix table, and references into a DOCX BytesIO buffer."""
    import docx

    d = docx.Document()
    d.add_heading(title, level=0)
    if disclaimer:
        p = d.add_paragraph()
        run = p.add_run(f"Note: {disclaimer}")
        run.italic = True

    for sec in sections:
        d.add_heading(str(sec.get("title", "")), level=1)
        for line in str(sec.get("content", "")).splitlines():
            s = line.rstrip()
            if not s:
                continue
            if re.match(r"^\s*[-*•]\s+", s):
                _add_runs(d.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*•]\s+", "", s))
            elif re.match(r"^\s*\d+\.\s+", s):
                _add_runs(d.add_paragraph(style="List Number"), re.sub(r"^\s*\d+\.\s+", "", s))
            else:
                _add_runs(d.add_paragraph(), s)

    if table_data and len(table_data) > 0:
        d.add_heading("Comparison Table", level=1)
        n_cols = max(len(r) for r in table_data)
        tbl = d.add_table(rows=len(table_data), cols=n_cols)
        tbl.style = "Table Grid"
        for r_idx, row in enumerate(table_data):
            for c_idx in range(n_cols):
                val = str(row[c_idx]) if c_idx < len(row) else ""
                tbl.cell(r_idx, c_idx).text = val

    if references:
        d.add_heading("References", level=1)
        for i, ref in enumerate(references, 1):
            d.add_paragraph(f"[{i}] {ref}")

    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)
    return buf


def export_to_pdf(
    title: str,
    sections: list[dict[str, Any]],
    references: list[str] | None = None,
    disclaimer: str = "",
) -> io.BytesIO:
    """Render structured sections into a clean multi-page A4 PDF using PyMuPDF Story."""
    import html

    import pymupdf

    parts = [f"<h1>{html.escape(title)}</h1>"]
    if disclaimer:
        parts.append(f"<p style='color:#475569;font-size:9.5pt;'><i>{html.escape(disclaimer)}</i></p>")
    for sec in sections:
        parts.append(f"<h2>{html.escape(str(sec.get('title', '')))}</h2>")
        for para in str(sec.get("content", "")).split("\n\n"):
            p = para.strip()
            if p:
                parts.append(f"<p>{html.escape(p).replace(chr(10), '<br/>')}</p>")
    if references:
        parts.append("<h2>References</h2><ol>")
        for ref in references:
            parts.append(f"<li>{html.escape(ref)}</li>")
        parts.append("</ol>")

    html_doc = (
        "<!doctype html><html><head><style>"
        "body{font-family:sans-serif;font-size:10.5pt;line-height:1.45;color:#0f172a}"
        "h1{color:#312e81;font-size:17pt;margin-bottom:8pt}"
        "h2{color:#1e293b;font-size:13pt;margin-top:12pt;margin-bottom:4pt}"
        "p,li{margin-bottom:6pt}"
        "</style></head><body>"
        + "".join(parts)
        + "</body></html>"
    )

    story = pymupdf.Story(html=html_doc)
    writer_buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(writer_buf)
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (45, 45, -45, -45)
    more = True
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
    writer.close()
    writer_buf.seek(0)
    return writer_buf


def export_bibtex_file(papers: list[dict[str, Any]]) -> str:
    """Format paper records into valid BibTeX entries."""
    entries: list[str] = []
    for p in papers:
        authors = str(p.get("authors") or "Unknown Author")
        first_last = re.sub(r"[^a-zA-Z0-9]", "", authors.split(",")[0].split()[-1]) if authors else "author"
        year = str(p.get("year") or "nd")
        title = str(p.get("title") or p.get("filename") or "Untitled")
        key_word = re.sub(r"[^a-zA-Z0-9]", "", title.split()[0]) if title.split() else "paper"
        cite_key = f"{first_last.lower()}{year}{key_word.lower()}"
        lines = [
            f"@article{{{cite_key},",
            f"  title = {{{title}}},",
            f"  author = {{{authors}}},",
            f"  year = {{{year}}},",
        ]
        if p.get("venue"):
            lines.append(f"  journal = {{{p['venue']}}},")
        if p.get("doi"):
            lines.append(f"  doi = {{{p['doi']}}},")
        lines.append("}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries)
