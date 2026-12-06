"""
Citation verification engine for ResearchLens AI.
Splits answers into factual claims, maps inline citations [Paper N, p. X] to retrieved passages,
and evaluates claim grounding via lexical overlap and verification metrics.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from core.config import settings
from core.schemas import ClaimVerification, SearchResult

logger = logging.getLogger("researchlens.citations")

_nli_model: Optional[Any] = None
_nli_load_error: Optional[str] = None


def _get_nli_score(premise: str, hypothesis: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Runs optional local NLI entailment check if settings.enable_nli_verifier is True.
    Returns (label_or_None, status_note_or_None). Degrades gracefully when unavailable.
    """
    global _nli_model, _nli_load_error
    if not settings.enable_nli_verifier:
        return None, None
    if _nli_model is None and _nli_load_error is None:
        try:
            from sentence_transformers import CrossEncoder
            _nli_model = CrossEncoder(settings.nli_model_name)
        except Exception as err:
            _nli_load_error = f"NLI verifier unavailable ({err}); lexical check used"
            logger.warning(_nli_load_error)
    if _nli_load_error:
        return None, _nli_load_error
    try:
        scores = _nli_model.predict([(premise, hypothesis)])
        row = scores[0]
        # cross-encoder/nli-deberta-v3-small logits order: [contradiction, entailment, neutral]
        if hasattr(row, "__len__") and len(row) >= 3:
            idx = int(max(range(3), key=lambda i: float(row[i])))
            label = ["contradiction", "entailment", "neutral"][idx]
            return label, None
    except Exception as err:
        return None, f"NLI inference failed ({err}); lexical check used"
    return None, None


def _extract_numeric_tokens(text: str) -> List[str]:
    """Extracts normalized numbers and percentages from text, skipping embedded model suffixes like GPT-3.5 or 7B."""
    if not text:
        return []
    matches = re.findall(r"(?<![A-Za-z0-9.\-])[-+]?\d[\d,]*(?:\.\d+)?%?(?![A-Za-z])", text)
    normalized = []
    for m in matches:
        val = m.replace(",", "").rstrip("%").lstrip("+")
        if val:
            normalized.append(val)
    return normalized


def _split_evidence_windows(text: str) -> List[str]:
    """Splits a chunk into 1-sentence and 2-sentence sliding windows for claim comparison."""
    if not text or not text.strip():
        return []
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    if not raw_sents:
        return [text.strip()]
    windows = list(raw_sents)
    for i in range(len(raw_sents) - 1):
        windows.append(f"{raw_sents[i]} {raw_sents[i + 1]}")
    return windows

CITATION_REGEX = re.compile(
    r"\[(?:Paper\s*(\d+)(?:,\s*p(?:p)?\.?\s*(\d+(?:-\d+)?))?|p(?:p)?\.?\s*(\d+(?:-\d+)?))\]",
    re.IGNORECASE,
)


def split_claims(text: str) -> List[str]:
    """
    Splits an answer into discrete claims (sentences) while preserving citation tags
    and protecting abbreviations like 'p.' and 'pp.'.
    """
    if not text or not text.strip():
        return []

    clean_text = text.strip()

    # Protect citations during splitting by masking bracketed citation blocks
    citations_found = []

    def mask_match(m):
        idx = len(citations_found)
        citations_found.append(m.group(0))
        return f"__CIT_{idx}__"

    masked_text = CITATION_REGEX.sub(mask_match, clean_text)

    # Split by standard sentence delimiters (period, exclamation, question) followed by whitespace and capital letter
    sentence_pattern = re.compile(r"(?<!\bp)(?<!\bpp)(?<!\be\.g)(?<!\bi\.e)(?<=[.!?])\s+(?=[A-Z0-9_\-])")
    raw_sentences = sentence_pattern.split(masked_text)

    claims = []
    for s in raw_sentences:
        s_stripped = s.strip()
        lines = s_stripped.split("\n")
        for line in lines:
            line_clean = line.strip().lstrip("-*•0123456789. ")
            if len(line_clean) > 5:
                # Unmask citations
                for idx, orig_cit in enumerate(citations_found):
                    line_clean = line_clean.replace(f"__CIT_{idx}__", orig_cit)
                claims.append(line_clean)

    return claims if claims else [clean_text]


def extract_citations_from_claim(claim: str) -> List[Dict[str, Any]]:
    """
    Extracts all citation instances from a single claim string.
    Supports: [Paper 1, p. 5], [Paper 2, pp. 3-4], [Paper 1], [p. 8].
    """
    citations = []
    matches = CITATION_REGEX.finditer(claim)
    for m in matches:
        paper_num_str = m.group(1)
        page_num_str = m.group(2) or m.group(3)

        paper_num = int(paper_num_str) if paper_num_str else None
        page_num = 1
        if page_num_str:
            page_start = page_num_str.split("-")[0]
            try:
                page_num = int(page_start)
            except ValueError:
                page_num = 1

        citations.append({
            "raw": m.group(0),
            "paper_num": paper_num,
            "page_num": page_num,
        })
    return citations


def clean_claim_text_without_citations(claim: str) -> str:
    """Removes inline citation brackets and cleans punctuation whitespace."""
    text = CITATION_REGEX.sub("", claim)
    # Fix whitespace before punctuation (e.g. "word ." -> "word.")
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def verify_claims(
    claims: List[str],
    retrieved_chunks: List[SearchResult],
    paper_number_map: Optional[Dict[int, str]] = None,
) -> List[ClaimVerification]:
    """
    Verifies each claim against the cited retrieved chunks using:
    1. Strict citation mapping (no cross-paper fallback; adjacent page tolerance logged).
    2. Sentence-level lexical alignment against cited passages.
    3. Numeric consistency validation (claim numbers/percentages must appear in cited evidence).
    4. Optional local NLI entailment check when ENABLE_NLI_VERIFIER=true.
    """
    verifications: List[ClaimVerification] = []
    supported_thresh = settings.citation_lexical_supported_threshold
    partial_thresh = settings.citation_lexical_partial_threshold

    for claim in claims:
        citations = extract_citations_from_claim(claim)
        claim_content = clean_claim_text_without_citations(claim)

        # Skip verification for conversational wrappers or disclaimer sentences
        lower_claim = claim_content.lower()
        if any(prefix in lower_claim for prefix in [
            "the uploaded papers do not contain",
            "missing information",
            "in summary",
            "based on the provided documents",
            "here is the analysis",
        ]):
            verifications.append(
                ClaimVerification(
                    claim_text=claim,
                    citation=None,
                    is_supported=True,
                    support_level="supported",
                    reason="System or meta-disclaimer sentence",
                    verification_method="disclaimer",
                )
            )
            continue

        if not citations:
            verifications.append(
                ClaimVerification(
                    claim_text=claim,
                    citation=None,
                    is_supported=False,
                    support_level="unsupported",
                    reason="No citation provided for this claim",
                    verification_method="lexical",
                )
            )
            continue

        highest_score = 0.0
        best_window = ""
        best_chunk_text = ""
        matched_any_chunk = False
        page_tolerance_notes: List[str] = []

        for cit in citations:
            target_paper_num = cit["paper_num"]
            target_page = cit["page_num"]

            if target_paper_num is not None and paper_number_map:
                mapped_id = paper_number_map.get(target_paper_num)
                if not mapped_id:
                    continue
                paper_chunks = [c for c in retrieved_chunks if c.paper_id == mapped_id]
            else:
                paper_chunks = retrieved_chunks

            exact_page_chunks = [
                c for c in paper_chunks if c.page_start <= target_page <= c.page_end
            ]
            if exact_page_chunks:
                candidate_chunks = exact_page_chunks
            else:
                adjacent_chunks = [
                    c for c in paper_chunks if abs(c.page_start - target_page) <= 1
                ]
                if adjacent_chunks:
                    adj_pages = sorted({c.page_start for c in adjacent_chunks})
                    logger.info(
                        f"Page tolerance used for citation {cit['raw']}: matched retrieved page(s) {adj_pages}"
                    )
                    page_tolerance_notes.append(
                        f"matched adjacent page {adj_pages[0]} for {cit['raw']}"
                    )
                candidate_chunks = adjacent_chunks

            if not candidate_chunks:
                continue

            matched_any_chunk = True
            for chunk in candidate_chunks:
                for win in _split_evidence_windows(chunk.text):
                    score_ratio = fuzz.ratio(claim_content.lower(), win.lower())
                    score_sort = fuzz.token_sort_ratio(claim_content.lower(), win.lower())
                    score_partial = fuzz.partial_ratio(claim_content.lower(), win.lower())
                    combined_score = max(score_ratio, score_sort, score_partial)

                    if combined_score > highest_score:
                        highest_score = combined_score
                        best_window = win
                        best_chunk_text = chunk.text

        raw_cit_str = ", ".join([c["raw"] for c in citations])

        if not matched_any_chunk:
            verifications.append(
                ClaimVerification(
                    claim_text=claim,
                    citation=raw_cit_str,
                    is_supported=False,
                    support_level="unsupported",
                    reason=f"Citation invalid: cited source {raw_cit_str} not found in retrieved passages",
                    citation_invalid=True,
                    verification_method="lexical",
                )
            )
            continue

        best_snippet = best_window[:250] + ("..." if len(best_window) > 250 else "")

        # Numeric consistency check against cited evidence chunk
        claim_nums = _extract_numeric_tokens(claim_content)
        ev_nums = set(_extract_numeric_tokens(best_chunk_text))
        missing_nums = [n for n in claim_nums if n not in ev_nums]

        if missing_nums:
            verifications.append(
                ClaimVerification(
                    claim_text=claim,
                    citation=raw_cit_str,
                    is_supported=False,
                    support_level="unsupported",
                    evidence_snippet=best_snippet,
                    reason=f"Numeric mismatch: claim number(s) {missing_nums} not found in cited evidence",
                    verification_method="lexical",
                )
            )
            continue

        # Optional NLI entailment check
        nli_label, nli_note = _get_nli_score(best_window, claim_content)
        ver_method = "lexical+nli" if nli_label is not None else "lexical"

        if nli_label == "contradiction":
            claim_supported = False
            support_level = "unsupported"
            reason = "NLI contradiction detected against cited evidence"
        elif highest_score >= supported_thresh or nli_label == "entailment":
            claim_supported = True
            support_level = "supported"
            reason = f"Evidence-aligned (lexical: {int(highest_score)}%)"
        elif highest_score >= partial_thresh:
            claim_supported = True
            support_level = "partially_supported"
            reason = f"Partial lexical alignment ({int(highest_score)}%)"
        else:
            claim_supported = False
            support_level = "unsupported"
            reason = f"Low lexical alignment ({int(highest_score)}%)"

        if page_tolerance_notes:
            reason += f" [{'; '.join(page_tolerance_notes)}]"
        if nli_note:
            reason += f" [{nli_note}]"

        verifications.append(
            ClaimVerification(
                claim_text=claim,
                citation=raw_cit_str,
                is_supported=claim_supported,
                support_level=support_level,
                evidence_snippet=best_snippet,
                reason=reason,
                verification_method=ver_method,
            )
        )

    return verifications


def compute_support_score(verifications: List[ClaimVerification]) -> float:
    """
    Computes overall proportion of verified claims:
    Supported = 1.0, Partially Supported = 0.5, Unsupported = 0.0.
    """
    if not verifications:
        return 1.0

    total_weight = 0.0
    for v in verifications:
        if v.support_level == "supported":
            total_weight += 1.0
        elif v.support_level == "partially_supported":
            total_weight += 0.5

    return round(total_weight / len(verifications), 2)
