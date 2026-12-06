"""
Literature review synthesis module for ResearchLens AI.
Performs thematic clustering over collection papers, generates structured 5-part
literature reviews with inline citations [Paper Title, p. X], verifies claims,
and incorporates mandatory academic drafting disclaimers.
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from sklearn.cluster import AgglomerativeClustering

from core.llm import get_llm_client
from core.llm.prompts import LITERATURE_REVIEW_SYNTHESIS_PROMPT
from core.schemas import LiteratureReviewDraft
from database.db_manager import DatabaseManager
from modules.embeddings import get_embedding_model
from modules.references import generate_references_list
from modules.research_extraction import extract_paper_components

logger = logging.getLogger("researchlens.lit_review")


def cluster_papers_thematically(
    papers: List[Dict[str, Any]],
    n_themes: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Groups papers into coherent thematic clusters using dense embeddings
    over paper title, keywords, and abstract.
    """
    if not papers:
        return {}

    if len(papers) <= 2:
        return {"Core Methodological Innovations": papers}

    # Prepare representative text per paper
    corpus = []
    for p in papers:
        text = f"{p.get('title', '')}. {p.get('abstract', '')}"
        corpus.append(text)

    try:
        model = get_embedding_model()
        embeddings = model.encode(corpus, normalize_embeddings=True)

        k = n_themes or min(3, len(papers))
        clustering = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
        cluster_labels = clustering.fit_predict(embeddings)

        clusters: Dict[str, List[Dict[str, Any]]] = {}
        buckets: Dict[int, List[Dict[str, Any]]] = {}
        for idx, label in enumerate(cluster_labels):
            buckets.setdefault(int(label), []).append(papers[idx])

        for label_id in sorted(buckets.keys()):
            group_papers = buckets[label_id]
            short_names = [
                gp["title"].split(":")[0].strip() for gp in group_papers[:2] if gp.get("title")
            ]
            label_suffix = " & ".join(dict.fromkeys(short_names)) or f"Cluster {label_id + 1}"
            theme_title = f"Theme {label_id + 1}: {label_suffix}"
            clusters[theme_title] = group_papers

        return clusters
    except Exception as err:
        logger.warning(f"Embedding clustering failed ({err}); grouping by paper titles.")
        return {"General Research Themes": papers}


_CITATION_TAG_RE = re.compile(r"\[([^\[\]]+?),\s*p\.?\s*(\d+)\]")


def _is_known_paper_citation(cited_name: str, cited_page: int, papers_info: List[Dict[str, Any]]) -> bool:
    """Checks whether [cited_name, p. cited_page] maps to an actual uploaded paper and valid page."""
    c_lower = cited_name.strip().lower()
    if not c_lower:
        return False
    for p in papers_info:
        t_lower = str(p.get("title") or "").strip().lower()
        short_lower = t_lower.split(":")[0].strip()
        n_pages = int(p.get("n_pages") or 0)
        if c_lower == t_lower or (short_lower and c_lower == short_lower) or (
            len(c_lower) >= 6 and (c_lower in t_lower or t_lower in c_lower)
        ):
            if n_pages > 0 and cited_page > n_pages:
                return False
            return cited_page >= 1
    return False


def _sanitize_grounded_section(
    raw_text: str,
    papers_info: List[Dict[str, Any]],
    fallback_text: str,
) -> str:
    """
    Filters out fabricated citations / uncited LLM claims, ensuring every substantive sentence
    carries a valid [Paper Title, p. X] citation referencing uploaded papers only.
    """
    if not raw_text or not raw_text.strip():
        return fallback_text

    kept_lines: List[str] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        sub_sentences = re.split(r"(?<=[.!?])\s+", s)
        valid_parts: List[str] = []
        for sent in sub_sentences:
            tags = _CITATION_TAG_RE.findall(sent)
            if not tags:
                continue
            all_valid = all(
                _is_known_paper_citation(name, int(pg), papers_info) for name, pg in tags
            )
            if all_valid:
                valid_parts.append(sent.strip())
        if valid_parts:
            kept_lines.append(" ".join(valid_parts))

    if not kept_lines:
        return fallback_text
    return "\n".join(kept_lines)


def _field_ref(exts: Dict[str, Any], key: str) -> Tuple[str, int]:
    """Safely fetches (value, page>=1) for an extracted field."""
    f = exts.get(key)
    val = f.value if f and f.value else "Not stated in paper"
    pg = int(f.page) if f and f.page and int(f.page) > 0 else 1
    return val, pg


def synthesize_literature_review(
    collection_id: str,
    paper_ids: Optional[List[str]] = None,
    db: Optional[DatabaseManager] = None,
    ref_style: str = "ieee",
) -> LiteratureReviewDraft:
    """
    Generates a complete, publication-structured literature review draft
    with 5 standard academic sections and inline citations.
    """
    if db is None:
        db = DatabaseManager()

    if paper_ids is None:
        all_papers = db.list_papers(collection_id)
        paper_ids = [p["id"] for p in all_papers if p["status"] == "ready"]

    if len(paper_ids) < 1:
        raise ValueError("At least 1 paper is required to synthesize a literature review.")

    papers_info = []
    for pid in paper_ids:
        p = db.get_paper(pid)
        if not p:
            continue
        exts = extract_paper_components(pid, db)
        papers_info.append({
            "id": pid,
            "title": p["title"] or p["filename"],
            "authors": p.get("authors") or "Not found",
            "year": p.get("year") or "N/A",
            "venue": p.get("venue") or "N/A",
            "doi": p.get("doi") or "",
            "n_pages": int(p.get("n_pages") or 0),
            "abstract": exts.get("abstract").value if exts.get("abstract") else "",
            "extractions": exts,
        })

    # Thematic clustering
    thematic_clusters = cluster_papers_thematically(papers_info)

    # Format bibliographic references
    formatted_refs = generate_references_list(papers_info, style=ref_style)

    # Build prompt context
    context_blocks = []
    for idx, p in enumerate(papers_info, 1):
        exts = p["extractions"]
        meth = exts.get("methodology")
        res = exts.get("results")
        lim = exts.get("limitations")
        fut = exts.get("future_work")

        block = (
            f"Paper #{idx}: {p['title']} ({p['authors']}, {p['year']})\n"
            f"- Objective: {exts.get('objective').value if exts.get('objective') else 'N/A'}\n"
            f"- Methodology: {meth.value if meth else 'N/A'} [p. {meth.page if meth else 1}]\n"
            f"- Quantitative Results: {res.value if res else 'N/A'} [p. {res.page if res else 1}]\n"
            f"- Declared Limitations: {lim.value if lim else 'N/A'} [p. {lim.page if lim else 1}]\n"
            f"- Future Work: {fut.value if fut else 'N/A'} [p. {fut.page if fut else 1}]\n"
        )
        context_blocks.append(block)

    full_context = "\n---\n".join(context_blocks)

    # Sentence-grounded fallback sections (every substantive claim cites [Title, p. X])
    intro_lines = []
    for p in papers_info:
        obj_val, obj_pg = _field_ref(p["extractions"], "objective")
        intro_lines.append(
            f"- **{p['title']}**: Addresses {obj_val} [{p['title']}, p. {obj_pg}]."
        )
    fallback_intro = "\n".join(intro_lines)

    meth_lines = []
    for p in papers_info:
        m_val, m_pg = _field_ref(p["extractions"], "methodology")
        meth_lines.append(f"- **{p['title']}**: Implements {m_val} [{p['title']}, p. {m_pg}].")
    fallback_meth = "\n".join(meth_lines)

    gaps_lines = []
    for p in papers_info:
        lim_val, lim_pg = _field_ref(p["extractions"], "limitations")
        gaps_lines.append(f"- **{p['title']}**: Notes limitation: {lim_val} [{p['title']}, p. {lim_pg}].")
    fallback_gaps = "\n".join(gaps_lines)

    conc_lines = []
    for p in papers_info:
        res_val, res_pg = _field_ref(p["extractions"], "results")
        fut_val, fut_pg = _field_ref(p["extractions"], "future_work")
        conc_lines.append(
            f"- **{p['title']}**: Reports {res_val} [{p['title']}, p. {res_pg}] and outlines future direction: {fut_val} [{p['title']}, p. {fut_pg}]."
        )
    fallback_conclusion = "\n".join(conc_lines)

    thematic_dict: Dict[str, str] = {}
    for theme_name, t_papers in thematic_clusters.items():
        t_lines = []
        for tp in t_papers:
            m_val, m_pg = _field_ref(tp["extractions"], "methodology")
            t_lines.append(f"- **{tp['title']}**: Explores {m_val} [{tp['title']}, p. {m_pg}].")
        thematic_dict[theme_name] = "\n".join(t_lines)

    intro_text = fallback_intro
    meth_comp_text = fallback_meth
    gaps_text = fallback_gaps
    conclusion_text = fallback_conclusion

    try:
        client = get_llm_client()
        prompt = (
            f"Synthesize an academic literature review section using ONLY the papers below.\n\n"
            f"{full_context}\n\n"
            f"Structure your review into:\n"
            f"1. Introduction\n"
            f"2. Methodological Comparison\n"
            f"3. Research Gaps & Open Challenges\n"
            f"4. Conclusion\n"
            f"Every single sentence MUST cite [Paper Title, p. X] from the supplied papers only."
        )

        llm_response = client.generate(
            prompt=prompt,
            system_prompt=LITERATURE_REVIEW_SYNTHESIS_PROMPT,
            temperature=0.1,
            max_tokens=1200,
        )

        if llm_response and len(llm_response.strip()) > 100:
            sections = llm_response.split("##")
            raw_intro = ""
            raw_meth = ""
            raw_gaps = ""
            raw_conc = ""
            for sec in sections:
                s_lower = sec.lower()
                if "intro" in s_lower:
                    raw_intro = sec.strip()
                elif "method" in s_lower or "compar" in s_lower:
                    raw_meth = sec.strip()
                elif "gap" in s_lower or "challenge" in s_lower or "limitation" in s_lower:
                    raw_gaps = sec.strip()
                elif "conclu" in s_lower:
                    raw_conc = sec.strip()

            intro_text = _sanitize_grounded_section(raw_intro, papers_info, fallback_intro)
            meth_comp_text = _sanitize_grounded_section(raw_meth, papers_info, fallback_meth)
            gaps_text = _sanitize_grounded_section(raw_gaps, papers_info, fallback_gaps)
            conclusion_text = _sanitize_grounded_section(raw_conc, papers_info, fallback_conclusion)

    except Exception as err:
        logger.warning(f"LLM literature review synthesis unavailable ({err}); constructing grounded template.")

    return LiteratureReviewDraft(
        title="Comparative Academic Literature Review",
        introduction=intro_text,
        thematic_synthesis=thematic_dict,
        methodological_comparison=meth_comp_text,
        research_gaps=gaps_text,
        conclusion=conclusion_text,
        references=formatted_refs,
        disclaimer=(
            "DRAFT: verify against the source. AI-generated draft — independently verify all cited claims, "
            "numerical metrics, and bibliographic references against the original papers before submission."
        ),
    )


def review_to_markdown(review: LiteratureReviewDraft) -> str:
    """Renders a LiteratureReviewDraft into clean GitHub-flavored Markdown."""
    lines = []
    lines.append(f"# {review.title}\n")
    lines.append(f"> ⚠️ **Mandatory Academic Notice:** {review.disclaimer}\n\n---\n")

    lines.append("## 1. Introduction\n")
    lines.append(review.introduction)
    lines.append("\n\n---\n")

    lines.append("## 2. Thematic Synthesis\n")
    for theme_name, theme_content in review.thematic_synthesis.items():
        lines.append(f"### {theme_name}\n")
        lines.append(theme_content)
        lines.append("\n")
    lines.append("---\n")

    lines.append("## 3. Methodological Comparison\n")
    lines.append(review.methodological_comparison)
    lines.append("\n\n---\n")

    lines.append("## 4. Research Gaps & Future Trajectories\n")
    lines.append(review.research_gaps)
    lines.append("\n\n---\n")

    lines.append("## 5. Conclusion\n")
    lines.append(review.conclusion)
    lines.append("\n\n---\n")

    lines.append("## References\n")
    for ref in review.references:
        lines.append(f"- {ref}")
    lines.append("\n")

    return "\n".join(lines)
