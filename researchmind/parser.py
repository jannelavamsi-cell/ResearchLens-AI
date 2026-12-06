"""Document parsing ported from ResearchMind: PDF (+ PyMuPDF tables & Gemini Vision OCR),
DOCX, EPUB, TXT, MD, HTML, plus metadata guessing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable

SUPPORTED = {".pdf", ".docx", ".epub", ".txt", ".md", ".markdown", ".html", ".htm"}
DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>]+)", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19[8-9]\d|20[0-4]\d)\b")


def _clean_cell(val: Any) -> str:
    if val is None:
        return ""
    return re.sub(r"\s+", " ", str(val)).strip()


def _dedup_headers(raw_headers: list[str], n_cols: int) -> list[str]:
    headers = [_clean_cell(h) or f"Col_{i + 1}" for i, h in enumerate(raw_headers[:n_cols])]
    while len(headers) < n_cols:
        headers.append(f"Col_{len(headers) + 1}")
    seen: dict[str, int] = {}
    unique: list[str] = []
    for h in headers:
        cnt = seen.get(h, 0) + 1
        seen[h] = cnt
        unique.append(h if cnt == 1 else f"{h}_{cnt}")
    return unique


def _extract_tables_on_page(page, page_num: int) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    if not hasattr(page, "find_tables"):
        return tables
    page_text_lines = [ln.strip() for ln in (page.get_text("text") or "").splitlines() if ln.strip()]
    captions = [ln for ln in page_text_lines if re.match(r"^table\s+\d+[:.\s]", ln, re.I)]
    try:
        found = page.find_tables()
        t_list = getattr(found, "tables", []) or []
    except Exception:
        return tables

    for idx, tab in enumerate(t_list, 1):
        raw = tab.extract() or []
        cleaned = [[_clean_cell(c) for c in row] for row in raw if any(_clean_cell(c) for c in row)]
        if len(cleaned) < 2:
            continue
        n_cols = max(len(r) for r in cleaned)
        if n_cols < 2:
            continue
        headers = _dedup_headers(cleaned[0], n_cols)
        rows = [(r + [""] * (n_cols - len(r)))[:n_cols] for r in cleaned[1:]]
        numeric_cells = sum(
            1 for r in rows for cell in r if re.search(r"\d+(?:\.\d+)?%?", cell)
        )
        caption = captions[idx - 1] if idx - 1 < len(captions) else ""
        tables.append(
            {
                "page_number": page_num,
                "table_index": idx,
                "headers": headers,
                "rows": rows,
                "row_count": len(rows),
                "col_count": n_cols,
                "caption": caption,
                "is_results_table": numeric_cells >= max(2, len(rows)),
            }
        )
    return tables


def parse_file(
    path: Path,
    ocr: Callable[[bytes], str] | None = None,
    ocr_progress: Callable[[int, int], None] | None = None,
) -> tuple[dict[int, str], dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Return (text_by_page, metadata, tables, scan_report)."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(path, ocr, ocr_progress)
    if ext == ".docx":
        pages, meta = _parse_docx(path)
        return pages, meta, [], {"has_scanned_pages": False, "scanned_pages_count": 0}
    if ext == ".epub":
        pages, meta = _parse_epub(path)
        return pages, meta, [], {"has_scanned_pages": False, "scanned_pages_count": 0}
    if ext in (".html", ".htm"):
        pages, meta = _parse_html(path.read_text(encoding="utf-8", errors="ignore"))
        return pages, meta, [], {"has_scanned_pages": False, "scanned_pages_count": 0}
    if ext in (".txt", ".md", ".markdown"):
        return {1: path.read_text(encoding="utf-8", errors="ignore")}, {}, [], {"has_scanned_pages": False, "scanned_pages_count": 0}
    raise ValueError(f"Unsupported file type: {ext}")


def _parse_pdf(path: Path, ocr, ocr_progress):
    import pymupdf

    doc = pymupdf.open(path)
    pages: dict[int, str] = {}
    tables: list[dict[str, Any]] = []
    meta = {k: v for k, v in (doc.metadata or {}).items() if v}
    scanned: list[int] = []

    for i, page in enumerate(doc, start=1):
        text = page.get_text("text") or ""
        if len(text.strip()) < 30:
            scanned.append(i)
        pages[i] = text
        tables.extend(_extract_tables_on_page(page, i))

    ocr_pages: set[int] = set()
    if ocr and scanned:
        for n, i in enumerate(scanned, 1):
            try:
                pix = doc[i - 1].get_pixmap(dpi=150)
                pages[i] = ocr(pix.tobytes("png"))
                ocr_pages.add(i)
            except Exception as e:  # noqa: BLE001
                pages[i] = pages[i] or f"[OCR failed on page {i}: {e}]"
            if ocr_progress:
                ocr_progress(n, len(scanned))

    out_meta = {
        "title": meta.get("title", ""),
        "authors": meta.get("author", ""),
        "num_pages": len(doc),
        "scanned_pages": len(scanned),
        "ocr_pages": sorted(ocr_pages),
    }
    scan_report = {
        "has_scanned_pages": bool(scanned),
        "scanned_pages_count": len(scanned),
        "ocr_applied": bool(ocr_pages),
    }
    doc.close()
    return pages, out_meta, tables, scan_report


def _parse_docx(path: Path):
    import docx

    d = docx.Document(str(path))
    paras = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            paras.append(" | ".join(c.text.strip() for c in row.cells))
    cp = d.core_properties
    return {1: "\n\n".join(paras)}, {"title": cp.title or "", "authors": cp.author or "", "num_pages": 1}


def _parse_epub(path: Path):
    import ebooklib
    from ebooklib import epub

    book = epub.read_epub(str(path))
    pages = {}
    n = 0
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        text, _ = _parse_html(item.get_content().decode("utf-8", errors="ignore"))
        if text[1].strip():
            n += 1
            pages[n] = text[1]
    title = (book.get_metadata("DC", "title") or [[""]])[0][0]
    creator = (book.get_metadata("DC", "creator") or [[""]])[0][0]
    return pages, {"title": title, "authors": creator, "num_pages": max(1, n)}


def _parse_html(html: str):
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer"]):
        t.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    text = soup.get_text("\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return {1: text}, {"title": title, "num_pages": 1}


def guess_metadata(pages: dict[int, str], meta: dict[str, Any], file_name: str) -> dict[str, Any]:
    """Infer title, authors, DOI, year, and page count from first pages & PDF metadata."""
    first = "\n".join(pages.get(p, "") for p in sorted(pages)[:2])
    title = (meta.get("title") or "").strip()
    lines = [ln.strip() for ln in first.splitlines() if len(ln.strip()) > 3]

    if not title or len(title) < 5 or title.lower().startswith(("microsoft", "untitled")):
        candidates = [ln for ln in lines[:10] if 15 < len(ln) < 200 and not ln.lower().startswith(("doi:", "arxiv:"))]
        title = candidates[0] if candidates else Path(file_name).stem

    authors = (meta.get("authors") or "").strip()
    if not authors and len(lines) >= 2:
        for ln in lines[1:6]:
            if re.search(r"\b(dr\.|prof\.|university|institute|department|@)\b|,", ln, re.I) and "doi" not in ln.lower():
                authors = ln[:250]
                break

    doi = ""
    m = DOI_RE.search(first)
    if m:
        doi = m.group(1).rstrip(".,;)")

    year = None
    ym = YEAR_RE.findall(first[:4000])
    if ym:
        year = int(max(ym, key=ym.count))

    return {
        "title": title[:300],
        "authors": authors[:300],
        "doi": doi,
        "year": year,
        "num_pages": meta.get("num_pages", len(pages)),
    }
