"""Paragraph- and section-aware text chunking ported from ResearchMind."""

from __future__ import annotations

import re
import uuid
from typing import Any

HEADER_RE = re.compile(
    r"^\s*(\d+(\.\d+)*\.?\s+)?(abstract|introduction|background|related work|method(s|ology)?|"
    r"methodology and architecture|approach|experiments?|experimental setup|results?|evaluation|"
    r"discussion|limitations?|conclusions?|future work|references)\b",
    re.IGNORECASE,
)


def count_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"(?<![.\n:])\n(?!\n)", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def _split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s]


def _normalize_section(header_line: str) -> str:
    low = header_line.lower()
    if "abstract" in low:
        return "Abstract"
    if "introduction" in low:
        return "Introduction"
    if "related work" in low or "background" in low:
        return "Related Work"
    if "method" in low or "approach" in low:
        return "Methodology"
    if "experiment" in low or "evaluation" in low:
        return "Experiments"
    if "result" in low:
        return "Results"
    if "discussion" in low:
        return "Discussion"
    if "limitation" in low:
        return "Limitations"
    if "future" in low:
        return "Future Work"
    if "conclusion" in low:
        return "Conclusion"
    if "reference" in low:
        return "References"
    return header_line[:60].strip()


def chunk_pages(
    text_by_page: dict[int, str],
    paper_id: str = "",
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[dict[str, Any]]:
    """Split pages into overlapping section-tagged chunks with page spans."""
    chunks: list[dict[str, Any]] = []
    section = "General"
    buf = ""
    buf_page_start: int | None = None
    buf_page_end: int | None = None
    overlap_chars = max(0, overlap * 4)

    def flush() -> None:
        nonlocal buf, buf_page_start, buf_page_end
        if buf.strip() and count_tokens(buf) > 15:
            chunks.append(
                {
                    "id": uuid.uuid4().hex[:16],
                    "paper_id": paper_id,
                    "chunk_index": len(chunks),
                    "page_start": buf_page_start or 1,
                    "page_end": buf_page_end or buf_page_start or 1,
                    "section_name": section,
                    "text": buf.strip(),
                    "token_count": count_tokens(buf.strip()),
                }
            )
        tail = buf[-overlap_chars:] if overlap_chars else ""
        buf = tail[tail.find(" ") + 1 :] if " " in tail else tail
        buf_page_start = None
        buf_page_end = None

    for page in sorted(text_by_page):
        if buf_page_start is not None and count_tokens(buf) >= chunk_size // 3:
            flush()
        raw_lines = [ln.strip() for ln in (text_by_page[page] or "").splitlines() if ln.strip()]
        # Detect inline section headers cleanly on line boundaries
        para_blocks: list[str] = []
        cur_para: list[str] = []
        for ln in raw_lines:
            if len(ln) < 90 and HEADER_RE.match(ln):
                if cur_para:
                    para_blocks.append("\n".join(cur_para))
                    cur_para = []
                para_blocks.append(ln)
            else:
                cur_para.append(ln)
        if cur_para:
            para_blocks.append("\n".join(cur_para))

        for block in para_blocks:
            para = _clean(block)
            if not para:
                continue
            if len(para) < 100 and HEADER_RE.match(para):
                if buf.strip() and count_tokens(buf) > 40:
                    flush()
                section = _normalize_section(para)
                if section == "References":
                    # Stop adding references as searchable chunks once references start
                    continue
            if section == "References":
                continue

            pieces = [para]
            if count_tokens(para) > chunk_size:
                pieces, cur = [], ""
                for s in _split_sentences(para):
                    if count_tokens(cur + " " + s) > chunk_size and cur:
                        pieces.append(cur.strip())
                        cur = ""
                    cur += (" " if cur else "") + s
                if cur.strip():
                    pieces.append(cur.strip())

            for piece in pieces:
                if buf_page_start is None:
                    buf_page_start = page
                buf_page_end = page
                if count_tokens(buf + "\n\n" + piece) > chunk_size and count_tokens(buf) > chunk_size // 2:
                    flush()
                    buf_page_start = page
                    buf_page_end = page
                buf += ("\n\n" if buf else "") + piece
    flush()
    return chunks
