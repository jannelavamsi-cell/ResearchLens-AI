"""
Section detection engine for ResearchLens AI.
Combines academic heading regex patterns and layout/structural heuristics
to partition scientific papers into standard research sections cleanly.
"""

import re
from typing import Dict, List, Optional, Tuple

from core.schemas import SectionSpan

# Standard canonical academic section categories
CANONICAL_SECTIONS = [
    "Abstract",
    "Introduction",
    "Related Work",
    "Methodology",
    "Experiments",
    "Results",
    "Discussion",
    "Limitations",
    "Future Work",
    "Conclusion",
    "References",
    "Appendix",
]

# Prefix extractor for numbered headings: '1.', '1.1', '3.2.1', 'III.', 'Section 5:', 'A.1'
_PREFIX_RE = re.compile(
    r"^(?:section\s+)?((?:\d+(?:\.\d+)*|[IVXLCDM]{1,6}|[A-Z]\.\d+|[A-Z](?=\.)))(?:[\.\s\:\-]+)(.+)$",
    re.IGNORECASE,
)

# Optional short title-cased subtitle suffix (e.g. 'and Architecture', ': Doc-React')
_SHORT_TAIL = r"(?:\s*(?::|\-|\&|\band\b|\bof\b)\s+[A-Z0-9][\w\-]*(?:\s+[A-Za-z0-9\-]+){0,3})?$"

# Regex patterns matching the normalized heading body (with prefix stripped)
SECTION_BODY_PATTERNS: Dict[str, List[re.Pattern]] = {
    "Abstract": [
        re.compile(r"^(?:abstract)$", re.IGNORECASE),
    ],
    "Introduction": [
        re.compile(r"^(?:introduction|overview)" + _SHORT_TAIL, re.IGNORECASE),
    ],
    "Related Work": [
        re.compile(
            r"^(?:related\s+work|prior\s+work|literature\s+review|background(?:\s+and\s+context)?|state\s+of\s+the\s+art)"
            + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Methodology": [
        re.compile(
            r"^(?:(?:proposed|our)\s+)?(?:methodology|methods|method|approach|architecture|system\s+design|model\s+formulation|framework|proposed\s+framework|algorithmic\s+approach|implementation\s+details|model)"
            + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Experiments": [
        re.compile(
            r"^(?:experiments|experimental\s+setup|experimental\s+design|evaluation\s+setup|empirical\s+evaluation|empirical\s+study|benchmark\s+setup|datasets\s+and\s+metrics)"
            + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Results": [
        re.compile(
            r"^(?:results|experimental\s+results|findings|quantitative\s+results|empirical\s+results|comparative\s+evaluation|performance\s+analysis|main\s+results)"
            + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Discussion": [
        re.compile(
            r"^(?:discussion|analysis|qualitative\s+analysis|ablation\s+study|ablation\s+studies|ablations|case\s+study|case\s+studies|error\s+analysis)"
            + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Limitations": [
        re.compile(
            r"^(?:limitations|threats\s+to\s+validity|broader\s+impact\s+and\s+limitations|ethical\s+considerations)"
            + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Future Work": [
        re.compile(
            r"^(?:future\s+work|future\s+directions|open\s+problems|future\s+research)" + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "Conclusion": [
        re.compile(
            r"^(?:conclusion|concluding\s+remarks|summary\s+and\s+conclusions|conclusions|summary)" + _SHORT_TAIL,
            re.IGNORECASE,
        ),
    ],
    "References": [
        re.compile(r"^(?:references|bibliography|literature\s+cited)$", re.IGNORECASE),
    ],
    "Appendix": [
        re.compile(r"^(?:appendix|appendices|supplementary\s+material)" + _SHORT_TAIL, re.IGNORECASE),
    ],
}

# Table-column or generic nouns that must NOT trigger as unnumbered standalone headings
_REQUIRE_NUMBER_IF_BARE = frozenset({"model", "method", "methods", "summary", "context", "analysis"})


def _parse_heading_components(line: str) -> Optional[Tuple[str, bool, Optional[str], bool]]:
    """
    Parses a candidate heading line into:
    (body_text, is_numbered, chapter_key, is_subsection).
    Returns None if the line violates basic heading syntax constraints.
    """
    clean_line = line.strip()
    if not clean_line or len(clean_line) > 60:
        return None

    # Reject code snippets, citations, bullets, or multi-sentence prose fragments
    if clean_line[0] in "[({\"'-•*" or any(ch in clean_line for ch in ("{", "}", "--", "==")):
        return None
    if clean_line.count('"') >= 1:
        return None
    if clean_line.endswith((",", ";", ":", "?", "!")):
        return None
    if ". " in clean_line:
        # Allow numbering like '1. Introduction' or 'III. METHODOLOGY', reject prose '. Given a'
        after_dot = clean_line.split(". ", 1)[1]
        if not re.match(r"^(?:\d+(?:\.\d+)*|[IVXLCDM]+|[A-Z](?:\.\d+)?)\.\s+", clean_line):
            if len(after_dot.split()) > 6 or clean_line.endswith("."):
                return None

    m = _PREFIX_RE.match(clean_line)
    if m:
        num_token = m.group(1).strip()
        body = m.group(2).strip()
        # Chapter key is top-level number/letter before first '.' (e.g. '3' from '3.1')
        chapter_key = num_token.split(".")[0].upper()
        is_subsection = "." in num_token and len(num_token.split(".")[1]) > 0
        is_numbered = True
    else:
        body = clean_line
        chapter_key = None
        is_subsection = False
        is_numbered = False

    # Reject trailing sentence period on unnumbered headings unless bare 'References.'
    if body.endswith("."):
        stripped = body.rstrip(".")
        if is_numbered or len(stripped.split()) > 2:
            return None
        body = stripped

    if not body or len(body) > 55 or len(body.split()) > 7:
        return None

    # Heading body must start with an uppercase letter (kills prose fragments like 'results in Table 1.')
    if not body[0].isupper():
        return None

    # Reject bare generic table-column words when unnumbered unless explicitly prefixed (e.g. 'Method: Foo')
    if not is_numbered and ":" not in body and body.lower() in _REQUIRE_NUMBER_IF_BARE:
        return None

    return body, is_numbered, chapter_key, is_subsection


def classify_heading_line(line: str) -> Optional[str]:
    """
    Checks if a single text line corresponds to a standard academic heading.
    Returns canonical section name or None.
    """
    parsed = _parse_heading_components(line)
    if parsed is None:
        return None
    body, _is_numbered, _chapter_key, _is_subsection = parsed

    for canonical, patterns in SECTION_BODY_PATTERNS.items():
        for pat in patterns:
            if pat.match(body):
                return canonical
    return None


def detect_sections_from_pages(pages: List[Tuple[int, str]]) -> List[SectionSpan]:
    """
    Scans sequential page texts to determine section boundaries.
    Applies structural guarantees:
    - Monotonic page/section flow (Abstract prioritized on page 1)
    - Subsection merging under numbered parent chapters (e.g., 3.1/3.2 -> chapter 3's section)
    - Terminal References/Bibliography rule (subsequent text can only transition to Appendix)
    - Clean section closing and confidence scoring on every SectionSpan.
    """
    if not pages:
        return [SectionSpan(section_name="Main Text", page_start=1, page_end=1, confidence=0.5)]

    total_pages = pages[-1][0]
    page_nonempty_before: Dict[Tuple[int, int], int] = {}

    # Candidate entries: (page_num, line_idx, canonical, is_numbered, chapter_key, is_subsection, conf)
    candidates: List[Tuple[int, int, str, bool, Optional[str], bool, float]] = []
    seen_canonical = set()
    active_chapters: Dict[str, str] = {}
    in_references = False
    in_appendix = False

    for page_num, text in pages:
        lines = text.split("\n")
        nonempty_so_far = 0
        for line_idx, raw_line in enumerate(lines):
            line_str = raw_line.strip()
            if not line_str:
                continue

            parsed = _parse_heading_components(line_str)
            canonical = classify_heading_line(line_str) if parsed is not None else None

            if canonical is not None and parsed is not None:
                body, is_numbered, chapter_key, is_subsection = parsed
                page_nonempty_before[(page_num, line_idx)] = nonempty_so_far

                # Guard against early References false positives on multi-page papers
                if canonical == "References" and total_pages >= 4 and page_num <= 2:
                    nonempty_so_far += 1
                    continue

                # Guard against false Abstract late in multi-page papers
                if canonical == "Abstract" and total_pages >= 3 and page_num > 2:
                    nonempty_so_far += 1
                    continue

                # Terminal References / Appendix rule: once References begins, no main-body
                # sections (Methodology, Related Work, etc.) can reopen; only Appendix is allowed.
                if in_appendix:
                    nonempty_so_far += 1
                    continue
                if in_references:
                    if canonical == "Appendix":
                        in_appendix = True
                    else:
                        nonempty_so_far += 1
                        continue

                # Subsection inheritance: keep e.g. '3.1 Setup' inside chapter 3's canonical section
                if chapter_key and not is_subsection and canonical != "Appendix":
                    active_chapters[chapter_key] = canonical
                elif chapter_key and is_subsection and chapter_key in active_chapters:
                    canonical = active_chapters[chapter_key]

                if canonical == "References":
                    in_references = True
                elif canonical == "Appendix":
                    in_appendix = True

                if canonical not in seen_canonical:
                    conf = 0.95 if is_numbered or canonical in ("Abstract", "References", "Appendix") else 0.85
                    candidates.append(
                        (page_num, line_idx, canonical, is_numbered, chapter_key, is_subsection, conf)
                    )
                    seen_canonical.add(canonical)

            nonempty_so_far += 1

    if not candidates:
        return [
            SectionSpan(
                section_name="Main Text",
                page_start=1,
                page_end=total_pages,
                confidence=0.5,
            )
        ]

    # Ensure Abstract on page 1 precedes Introduction on page 1 if two-column extraction flipped order
    abstract_idx = next((i for i, c in enumerate(candidates) if c[2] == "Abstract" and c[0] == 1), None)
    intro_idx = next((i for i, c in enumerate(candidates) if c[2] == "Introduction" and c[0] == 1), None)
    if abstract_idx is not None and intro_idx is not None and abstract_idx > intro_idx:
        abs_item = candidates.pop(abstract_idx)
        candidates.insert(intro_idx, abs_item)

    spans: List[SectionSpan] = []
    for idx, (start_page, _line_idx, section_name, _num, _chap, _sub, conf) in enumerate(candidates):
        if idx + 1 < len(candidates):
            next_start, next_line_idx = candidates[idx + 1][0], candidates[idx + 1][1]
            if next_start == start_page:
                end_page = start_page
            else:
                preceding_lines = page_nonempty_before.get((next_start, next_line_idx), 0)
                # Close on previous page when next section begins right at top of next_start
                end_page = (next_start - 1) if preceding_lines <= 1 else next_start
                end_page = max(start_page, end_page)
        else:
            end_page = total_pages

        spans.append(
            SectionSpan(
                section_name=section_name,
                page_start=start_page,
                page_end=end_page,
                confidence=conf,
            )
        )

    return spans
