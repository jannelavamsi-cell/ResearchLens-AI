"""
Bibliographic metadata extraction engine for ResearchLens AI.
Extracts title, authors, publication year, venue, and DOI from PDF metadata
and first-page layout heuristics, with optional Crossref API enrichment.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pymupdf
import requests

from core.logging_config import get_logger
from core.schemas import PaperMetadata

logger = get_logger("metadata_extraction")

DOI_PATTERN = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
ARXIV_PATTERN = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")

_MARGIN_NOISE_RE = re.compile(
    r"^(arxiv:\s*\d|proceedings of|findings of|conference on|volume \d|issn|isbn|doi:|©)",
    re.IGNORECASE,
)
_VENUE_LINE_RE = re.compile(
    r"(Findings of the Association for Computational Linguistics:[^,\n]+|"
    r"Proceedings of (?:the )?(?:\d+\w*\s+Annual\s+)?[^,\n]+|"
    r"Transactions of (?:the )?[^,\n]+|"
    r"Journal of [^,\n]+|"
    r"(?:IEEE|ACM)\s+(?:International\s+)?Conference[^,\n]+)",
    re.IGNORECASE,
)
_AFFILIATION_STOP_RE = re.compile(
    r"(@|\{|\bhttp|\bdoi:|\babstract\b|^\s*1\.?\s*introduction\b|\bkeywords\b|"
    r"\buniversity\b|\binstitute\b|\bschool of\b|\bdepartment of\b|\bcollege\b|"
    r"\blaboratory\b|\bkey lab\b|\binc\.|\bcorp\.|\bltd\.|\bco\.|\bgmbh\b)",
    re.IGNORECASE,
)
_AUTHOR_CLEAN_SYMBOLS_RE = re.compile(r"[\d\*∗†‡§¶\^✉]+")


class MetadataExtractor:
    """Extracts bibliographic information from academic PDFs."""

    def __init__(self, enable_online_enrichment: bool = True) -> None:
        self.enable_online_enrichment = enable_online_enrichment

    def _extract_doi_and_year(self, text: str) -> Tuple[Optional[str], Optional[int]]:
        """Searches text for DOI strings and publication years."""
        doi = None
        year = None

        doi_match = DOI_PATTERN.search(text)
        if doi_match:
            doi = doi_match.group(1).rstrip(".,;)")

        # Prefer explicit publication/copyright/arXiv date markers across the full page first
        priority_patterns = [
            re.compile(r"(?:©|Published\s+in|Proceedings\s+of|Findings\s+of|arXiv:[^\n]+?)[^\n]*?\b(19\d{2}|20\d{2})\b", re.IGNORECASE),
            re.compile(
                r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
                r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
                r"\b[^\n]{0,20}\b(19\d{2}|20\d{2})\b",
                re.IGNORECASE,
            ),
        ]
        priority_years: List[int] = []
        for pat in priority_patterns:
            for y_str in pat.findall(text):
                y_val = int(y_str)
                if 1950 <= y_val <= 2030:
                    priority_years.append(y_val)

        if priority_years:
            year = max(priority_years)
        else:
            # Check arXiv YYMM identifier if present
            arxiv_m = ARXIV_PATTERN.search(text)
            if arxiv_m:
                yy = int(arxiv_m.group(1)[:2])
                cand_year = 2000 + yy if yy <= 35 else 1900 + yy
                if 1990 <= cand_year <= 2030:
                    year = cand_year

        # Short-snippet / header fallback when no explicit publication line matched
        if year is None and len(text) <= 2500:
            valid_years = [int(y) for y in YEAR_PATTERN.findall(text) if 1950 <= int(y) <= 2030]
            if valid_years:
                year = max(valid_years)

        return doi, year

    def _extract_venue(self, text: str) -> Optional[str]:
        """Extracts conference/journal venue or arXiv identifier when present on page 1."""
        for line in text.splitlines():
            clean = line.strip()
            if not clean:
                continue
            m = _VENUE_LINE_RE.search(clean)
            if m:
                venue = re.sub(r"\s+", " ", m.group(1)).strip(" ,.;")
                if len(venue) >= 6:
                    return venue

        arxiv_m = ARXIV_PATTERN.search(text)
        if arxiv_m:
            return f"arXiv:{arxiv_m.group(1)}"

        return None

    @staticmethod
    def _clean_author_line(raw: str) -> str:
        """Removes numeric/unicode footnote markers and collapses orphaned commas."""
        cleaned = _AUTHOR_CLEAN_SYMBOLS_RE.sub("", raw)
        # Normalize 'and' separators inside ACL author lines only when separating comma-lists
        cleaned = re.sub(r"\s+and\s+", ", ", cleaned)
        cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
        cleaned = re.sub(r"\s+,", ",", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip(" ,;")

    def _extract_first_page_heuristics(
        self, doc: pymupdf.Document
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Extracts title and authors from first page by inspecting font sizes and line sequence.
        Collects full multi-line author blocks between title and affiliations/Abstract.
        """
        if len(doc) == 0:
            return None, None

        page = doc[0]
        blocks = page.get_text("dict").get("blocks", [])
        max_top_y = page.rect.height * 0.80

        raw_lines: List[Tuple[float, float, float, str]] = []
        for b in blocks:
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                y0 = float(line.get("bbox", [0.0, 0.0, 0.0, 0.0])[1])
                x0 = float(line.get("bbox", [0.0, 0.0, 0.0, 0.0])[0])
                if y0 > max_top_y:
                    continue
                line_spans = line.get("spans", [])
                if not line_spans:
                    continue
                span_text = " ".join(s.get("text", "").strip() for s in line_spans if s.get("text", "").strip())
                avg_size = max(s.get("size", 0.0) for s in line_spans)
                clean_span = re.sub(r"\s+", " ", span_text).strip()
                if clean_span and not _MARGIN_NOISE_RE.search(clean_span):
                    raw_lines.append((y0, x0, avg_size, clean_span))

        raw_lines.sort(key=lambda item: (round(item[0], 1), item[1]))
        text_spans: List[Tuple[float, str]] = [(sz, txt) for _y, _x, sz, txt in raw_lines]

        if not text_spans:
            return None, None

        # Prefer largest body/title font size
        max_size = max(size for size, _ in text_spans)
        title_parts = [t for size, t in text_spans if abs(size - max_size) < 1.1]
        title_candidate = " ".join(title_parts) if title_parts else None

        # Find index after last title span, then scan down to Abstract/affiliations
        last_title_idx = -1
        for idx, (size, t) in enumerate(text_spans):
            if abs(size - max_size) < 1.1 and t in title_parts:
                last_title_idx = idx

        author_segments: List[str] = []
        if last_title_idx >= 0:
            for _size, t in text_spans[last_title_idx + 1 :]:
                if len(author_segments) >= 12:
                    break
                # Stop at Abstract, section headings, emails, or affiliations
                if _AFFILIATION_STOP_RE.search(t):
                    break
                # Stop if line looks like long prose narrative rather than author names
                cleaned = self._clean_author_line(t)
                alpha_words = [w for w in cleaned.split() if any(ch.isalpha() for ch in w)]
                if len(alpha_words) > 22:
                    break
                if cleaned and len(cleaned) > 2:
                    author_segments.append(cleaned)

        author_candidate = None
        if author_segments:
            joined = ", ".join(author_segments)
            joined = re.sub(r"\s*,\s*(?:,\s*)+", ", ", joined).strip(" ,;")
            if joined:
                author_candidate = joined

        return title_candidate, author_candidate

    def enrich_via_crossref(self, doi: str) -> Dict[str, Any]:
        """Queries Crossref API to enrich paper metadata (offline-safe)."""
        if not self.enable_online_enrichment or not doi:
            return {}

        url = f"https://api.crossref.org/works/{doi}"
        headers = {"User-Agent": "ResearchLensAI/1.0 (mailto:researchlens@academic.edu)"}

        try:
            res = requests.get(url, headers=headers, timeout=3.0)
            if res.status_code == 200:
                item = res.json().get("message", {})
                title = item.get("title", [None])[0]
                authors_list = [
                    f"{a.get('given', '')} {a.get('family', '')}".strip()
                    for a in item.get("author", [])
                ]
                authors = ", ".join(authors_list) if authors_list else None
                year = None
                pub_parts = item.get("published", {}).get("date-parts", [[]])[0]
                if pub_parts:
                    year = pub_parts[0]
                venue = item.get("container-title", [None])[0]

                return {
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "venue": venue,
                    "doi": doi,
                }
        except Exception as e:
            logger.debug(f"Crossref lookup failed for DOI {doi}: {e}")

        return {}

    def extract_metadata(self, file_path: str) -> PaperMetadata:
        """Extracts complete bibliographic metadata from a PDF file. Absent fields remain None."""
        path = Path(file_path)
        doc = pymupdf.open(str(path))

        try:
            meta = doc.metadata or {}
            first_page_text = doc[0].get_text() if len(doc) > 0 else ""

            doi, year = self._extract_doi_and_year(first_page_text)
            venue = self._extract_venue(first_page_text)
            layout_title, layout_authors = self._extract_first_page_heuristics(doc)

            pdf_title = (meta.get("title") or "").strip() or None
            pdf_author = (meta.get("author") or "").strip() or None
            if pdf_author:
                pdf_author = self._clean_author_line(pdf_author) or None

            final_title = layout_title or pdf_title or path.stem.replace("_", " ").title()
            final_authors = layout_authors or pdf_author or None
            final_venue = venue

            if doi and self.enable_online_enrichment:
                crossref_data = self.enrich_via_crossref(doi)
                if crossref_data:
                    final_title = crossref_data.get("title") or final_title
                    final_authors = crossref_data.get("authors") or final_authors
                    year = crossref_data.get("year") or year
                    final_venue = crossref_data.get("venue") or final_venue
        finally:
            doc.close()

        return PaperMetadata(
            title=final_title,
            authors=final_authors,
            year=year,
            venue=final_venue,
            doi=doi,
        )
