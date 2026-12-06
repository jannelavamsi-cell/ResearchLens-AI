"""
Research gaps and opportunity discovery module for ResearchLens AI.
Aggregates author-declared limitations and proposed future directions across literature,
performs frequency analysis, and synthesizes grounded, actionable research opportunities.
"""

import logging
from typing import Any, Dict, List, Optional

from core.schemas import ResearchGapItem
from database.db_manager import DatabaseManager
from modules.research_extraction import extract_paper_components

logger = logging.getLogger("researchlens.gaps")


# Known recurrent challenge taxonomies in ML/NLP
TAXONOMY_PATTERNS = {
    "Computational Scalability & Efficiency": [
        "computational cost", "gpu", "memory", "training time", "latency", "scale",
        "parameters", "resource-intensive", "throughput", "inference time",
    ],
    "Domain Generalization & Robustness": [
        "generalization", "out-of-domain", "distribution shift", "transferability",
        "domain-specific", "unseen", "adversarial", "robustness", "cross-domain",
    ],
    "Data Scarcity & Annotation Bottlenecks": [
        "scarcity", "annotation", "labeled data", "small sample", "few-shot",
        "data collection", "data imbalance", "unlabeled", "manual curation",
    ],
    "Explainability & Mechanistic Interpretability": [
        "interpretability", "black-box", "explainability", "transparency",
        "attention weights", "causal", "hallucination", "alignment",
    ],
    "Multimodal & Temporal Fusion": [
        "multimodal", "temporal", "dynamic", "heterogeneous", "time-series",
        "video", "audio", "long-context", "streaming",
    ],
    "Document Structure & Layout Intelligence": [
        "document structure", "table understanding", "hierarchical reasoning",
        "visual layout", "multi-column", "reading order", "pdf extraction",
        "complex formatting", "heterogeneous documents",
    ],
    "Evaluation Rigor & Benchmark Integrity": [
        "benchmark contamination", "data leakage", "evaluation bias",
        "metric validity", "ground truth noise", "comparability", "unseen benchmarks",
    ],
}


def discover_research_gaps(
    collection_id: str,
    paper_ids: Optional[List[str]] = None,
    db: Optional[DatabaseManager] = None,
) -> List[ResearchGapItem]:
    """
    Analyzes all author-declared limitations and future work items across selected papers.
    Clusters common themes and returns ranked ResearchGapItem opportunities.
    """
    if db is None:
        db = DatabaseManager()

    if paper_ids is None:
        all_papers = db.list_papers(collection_id)
        paper_ids = [p["id"] for p in all_papers if p["status"] == "ready"]

    if not paper_ids:
        return []

    # Aggregate extracted limitations and future directions
    extracted_limitations: List[Dict[str, Any]] = []

    for pid in paper_ids:
        paper = db.get_paper(pid)
        if not paper:
            continue
        title = paper["title"] or paper["filename"]

        exts = extract_paper_components(pid, db)
        lim = exts.get("limitations")
        fut = exts.get("future_work")

        if lim and lim.value != "Not stated in paper":
            extracted_limitations.append({
                "paper_id": pid,
                "paper_title": title,
                "field_name": "limitations",
                "value": lim.value,
                "evidence_quote": lim.evidence_quote,
                "page": lim.page,
            })

        if fut and fut.value != "Not stated in paper":
            extracted_limitations.append({
                "paper_id": pid,
                "paper_title": title,
                "field_name": "future_work",
                "value": fut.value,
                "evidence_quote": fut.evidence_quote,
                "page": fut.page,
            })

    # Group by taxonomy pattern
    grouped_gaps: Dict[str, List[Dict[str, Any]]] = {}
    for item in extracted_limitations:
        text = (item["value"] + " " + item["evidence_quote"]).lower()
        matched = False
        for category, terms in TAXONOMY_PATTERNS.items():
            if any(term in text for term in terms):
                grouped_gaps.setdefault(category, []).append(item)
                matched = True
                break
        if not matched:
            grouped_gaps.setdefault("Methodological Constraints & Open Questions", []).append(item)

    gap_items: List[ResearchGapItem] = []

    for category, items in grouped_gaps.items():
        if not items:
            continue

        distinct_papers = []
        seen_pids = set()
        for it in items:
            if it["paper_id"] not in seen_pids:
                seen_pids.add(it["paper_id"])
                distinct_papers.append({
                    "paper_title": it["paper_title"],
                    "page": it["page"],
                    "limitation_quote": it["evidence_quote"] or it["value"],
                })

        freq = len(distinct_papers)
        evidence_refs = "; ".join(
            f"{d['paper_title']} [p. {d['page']}]" for d in distinct_papers
        )

        # Formulate direction based on category
        if "Scalability" in category:
            direction = (
                "Develop model compression, parameter-efficient fine-tuning (PEFT), "
                "or sparse attention architectures to mitigate severe training and memory overheads."
            )
            base_rationale = "Directly addresses author-acknowledged hardware and computational bottlenecks."
        elif "Generalization" in category:
            direction = (
                "Investigate invariant representation learning and multi-domain benchmark stress-testing "
                "to evaluate behavior under real-world domain shifts."
            )
            base_rationale = "Counteracts observed degradation under out-of-distribution shifts."
        elif "Data Scarcity" in category:
            direction = (
                "Explore synthetic data generation, self-supervised contrastive pre-training, "
                "and active learning to reduce dependence on costly manual annotations."
            )
            base_rationale = "Overcomes small sample sizes and annotation bottlenecks cited by authors."
        elif "Explainability" in category:
            direction = (
                "Incorporate mechanistic interpretability probes and causal attribution frameworks "
                "to ensure decisions are inspectable by domain experts."
            )
            base_rationale = "Resolves black-box trust barriers highlighted in deployment discussions."
        elif "Multimodal" in category:
            direction = (
                "Design unified cross-modal and long-context memory architectures combining visual, "
                "textual, and temporal representations without truncation."
            )
            base_rationale = "Targets cross-modal fragmentation and long-context reasoning limits."
        elif "Document Structure" in category:
            direction = (
                "Combine layout-aware hierarchical chunking with vision-assisted table/figure parsing "
                "to preserve multi-column reading order and nested cell semantics."
            )
            base_rationale = "Addresses structural loss during PDF, table, and multi-column extraction."
        elif "Evaluation Rigor" in category:
            direction = (
                "Adopt leakage-audited evaluation splits, standardized metric definitions, "
                "and paired statistical significance checks across identical benchmarks."
            )
            base_rationale = "Mitigates benchmark contamination and metric incompatibility concerns."
        else:
            direction = (
                "Design unified hybrid frameworks integrating structured relational reasoning "
                "with dense contextual semantics."
            )
            base_rationale = "Addresses recurrent single-paradigm constraints declared in the corpus."

        paper_noun = "paper" if freq == 1 else "papers"
        gap_statement = f"{category}: Cited in {freq} {paper_noun} ({evidence_refs})."
        rationale = f"{base_rationale} Grounded in {freq} {paper_noun}: {evidence_refs}."

        gap_items.append(
            ResearchGapItem(
                gap_statement=gap_statement,
                supporting_papers=distinct_papers,
                frequency_count=freq,
                suggested_direction=direction,
                rationale=rationale,
            )
        )

    # Sort descending by frequency count
    gap_items.sort(key=lambda g: g.frequency_count, reverse=True)
    return gap_items
