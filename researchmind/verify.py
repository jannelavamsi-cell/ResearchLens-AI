"""Verification ported from ResearchMind: DOI/title metadata verification across
OpenAlex/Crossref/Semantic Scholar + lexical/LLM claim verification."""

from __future__ import annotations

import json
import re
from difflib import SequenceMatcher

import httpx

from .config import Settings, get_settings
from .gemini import Gemini
from .schemas import ClaimVerification, SearchResult
from .search import format_context

UA = {"User-Agent": "ResearchMind-Python/1.0"}
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)


def _get(url: str, params: dict | None = None) -> dict | None:
    try:
        r = httpx.get(url, params=params, headers=UA, timeout=15, follow_redirects=True)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def lookup_openalex(doi: str = "", title: str = "") -> dict | None:
    d = _get(f"https://api.openalex.org/works/https://doi.org/{doi}") if doi else (
        (_get("https://api.openalex.org/works", {"search": title, "per-page": 1}) or {}).get("results", [None])[0]
    )
    if not d:
        return None
    return {
        "source": "OpenAlex",
        "title": d.get("title") or d.get("display_name"),
        "year": d.get("publication_year"),
        "doi": (d.get("doi") or "").replace("https://doi.org/", ""),
        "authors": ", ".join(a["author"]["display_name"] for a in d.get("authorships", [])[:10]),
        "citations": d.get("cited_by_count"),
        "retracted": d.get("is_retracted"),
    }


def lookup_crossref(doi: str = "", title: str = "") -> dict | None:
    if doi:
        d = (_get(f"https://api.crossref.org/works/{doi}") or {}).get("message")
    else:
        items = ((_get("https://api.crossref.org/works", {"query.bibliographic": title, "rows": 1}) or {}).get("message") or {}).get("items") or []
        d = items[0] if items else None
    if not d:
        return None
    return {
        "source": "Crossref",
        "title": (d.get("title") or [""])[0],
        "doi": d.get("DOI"),
        "citations": d.get("is-referenced-by-count"),
    }


def verify_reference(text: str) -> dict:
    """Verify a DOI or title across OpenAlex and Crossref."""
    m = DOI_RE.search(text)
    doi = m.group(0).rstrip(".,;)") if m else ""
    title = "" if doi else text.strip()
    results = [r for r in (lookup_openalex(doi, title), lookup_crossref(doi, title)) if r]
    verdict = "not_found"
    if results:
        titles = {re.sub(r"\W+", "", (r.get("title") or "").lower())[:60] for r in results}
        verdict = "verified" if len(results) >= 2 and len(titles) == 1 else "partial"
        if any(r.get("retracted") for r in results):
            verdict = "retracted"
    return {"query": text, "doi": doi, "verdict": verdict, "results": results}


def verify_quote_in_pages(quote: str, pages_by_num: dict[int, str], claimed_page: int = 1) -> tuple[bool, int]:
    """Verify whether an evidence quote appears (exact or fuzzy) in the paper pages."""
    q_norm = re.sub(r"\s+", " ", (quote or "").strip().lower())
    if not q_norm or len(q_norm) < 12 or q_norm == "not stated in paper":
        return False, claimed_page

    order = [claimed_page] + [p for p in sorted(pages_by_num) if p != claimed_page]
    for pno in order:
        txt = re.sub(r"\s+", " ", (pages_by_num.get(pno) or "").lower())
        if not txt:
            continue
        if q_norm in txt:
            return True, pno
        # Check longest 45-char slice or token overlap
        probe = q_norm[: min(45, len(q_norm))]
        if len(probe) >= 18 and probe in txt:
            return True, pno
        q_words = set(re.findall(r"[a-z0-9]+", q_norm))
        t_words = set(re.findall(r"[a-z0-9]+", txt))
        if len(q_words) >= 5 and len(q_words & t_words) / len(q_words) >= 0.72:
            return True, pno
        if SequenceMatcher(None, q_norm[:120], txt[: max(1500, len(txt))]).quick_ratio() >= 0.85:
            return True, pno
    return False, claimed_page


def verify_answer_claims(
    answer: str,
    hits: list[SearchResult],
    gem: Gemini | None = None,
    settings: Settings | None = None,
) -> tuple[list[ClaimVerification], float]:
    """Verify sentences in the RAG answer against retrieved evidence excerpts."""
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\[[^\]]+\]", "", answer or ""))
        if len(s.strip()) > 25
    ]
    if not sentences or not hits:
        return [], 0.0 if sentences else 1.0

    if gem is not None:
        cfg = settings or get_settings()
        prompt = f"""Check each sentence of the ANSWER against the EVIDENCE excerpts.
Return JSON:
{{"claims": [{{"claim_text": "<sentence>", "support_level": "supported|partially_supported|unsupported", "reason": "<brief reason in {cfg.output_language}>"}}]}}

ANSWER:
{answer[:3500]}

EVIDENCE:
{format_context(hits, max_chars=12000)}"""
        try:
            raw = gem.generate(prompt, json_mode=True, temperature=0.0, max_tokens=2048)
            s, e = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[s : e + 1]).get("claims", [])
            verifications: list[ClaimVerification] = []
            for item in parsed[:8]:
                lvl = str(item.get("support_level", "partially_supported")).lower()
                if lvl not in ("supported", "partially_supported", "unsupported"):
                    lvl = "partially_supported"
                verifications.append(
                    ClaimVerification(
                        claim_text=str(item.get("claim_text", "")),
                        is_supported=(lvl in ("supported", "partially_supported")),
                        support_level=lvl,
                        reason=str(item.get("reason") or ""),
                    )
                )
            if verifications:
                score = sum(
                    1.0 if v.support_level == "supported" else (0.5 if v.support_level == "partially_supported" else 0.0)
                    for v in verifications
                ) / len(verifications)
                return verifications, round(score, 2)
        except Exception:
            pass

    # Deterministic token-overlap verification fallback
    ev_tokens = [set(re.findall(r"[a-z0-9]+", h.text.lower())) for h in hits]
    verifications = []
    for sent in sentences[:6]:
        s_toks = {t for t in re.findall(r"[a-z0-9]+", sent.lower()) if len(t) > 2}
        best = max((len(s_toks & et) / max(1, len(s_toks)) for et in ev_tokens), default=0.0)
        if best >= 0.45:
            lvl = "supported"
        elif best >= 0.25:
            lvl = "partially_supported"
        else:
            lvl = "unsupported"
        verifications.append(
            ClaimVerification(
                claim_text=sent,
                is_supported=(lvl != "unsupported"),
                support_level=lvl,
                reason=f"Lexical evidence overlap: {int(best * 100)}%",
            )
        )
    score = sum(
        1.0 if v.support_level == "supported" else (0.5 if v.support_level == "partially_supported" else 0.0)
        for v in verifications
    ) / max(1, len(verifications))
    return verifications, round(score, 2)
