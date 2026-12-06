"""
Structured research extraction module for ResearchLens AI.
Extracts 9 core academic components with physical page citations and evidence quotes,
and verifies quotes against page text using fuzzy matching.
"""

import json
import logging
import re
from typing import Dict, List

import spacy
from rapidfuzz import fuzz
from spacy.matcher import Matcher

from core.config import settings
from core.llm import get_llm_client
from core.llm.prompts import EXTRACTION_SYSTEM_PROMPT, PROMPTS_VERSION
from core.schemas import ExtractedField, StructuredPaperExtraction
from database.db_manager import DatabaseManager

VERIFIER_VERSION = "2.0.0"

logger = logging.getLogger("researchlens.extraction")

_spacy_nlp_extract = None


def get_spacy_nlp_extract():
    """Lazy loader for spaCy pipeline in extraction module."""
    global _spacy_nlp_extract
    if _spacy_nlp_extract is None:
        try:
            _spacy_nlp_extract = spacy.load("en_core_web_sm")
        except Exception:
            _spacy_nlp_extract = spacy.blank("en")
    return _spacy_nlp_extract


def extract_scientific_entities(text: str) -> Dict[str, List[str]]:
    """
    Extracts structured scientific entities (metrics, benchmarks, architectures)
    from text using rule-based spaCy pattern matching.
    """
    if not text:
        return {"metrics": [], "architectures": [], "datasets": []}
    nlp = get_spacy_nlp_extract()
    doc = nlp(text[:12000])
    matcher = Matcher(nlp.vocab)

    metric_patterns = [
        [
            {
                "LOWER": {
                    "IN": [
                        "accuracy", "acc", "f1", "precision", "recall", "bleu",
                        "rouge", "auc", "map", "ndcg", "mrr", "loss", "perplexity"
                    ]
                }
            }
        ],
        [{"LOWER": "exact"}, {"LOWER": "match"}],
        [{"LOWER": "top"}, {"LOWER": "-"}, {"IS_DIGIT": True}],
    ]
    matcher.add("METRIC", metric_patterns)

    arch_patterns = [
        [
            {
                "LOWER": {
                    "IN": [
                        "transformer", "bert", "roberta", "llama", "gpt", "resnet",
                        "gnn", "lstm", "rag", "t5", "mistral", "autoencoder"
                    ]
                }
            }
        ],
        [{"IS_TITLE": True}, {"LOWER": "net"}],
    ]
    matcher.add("ARCHITECTURE", arch_patterns)

    dataset_patterns = [
        [
            {
                "LOWER": {
                    "IN": [
                        "glue", "superglue", "squad", "imagenet", "retrievalqa",
                        "mmlongbench", "hotpotqa", "triviaqa", "pubmed", "coqa"
                    ]
                }
            }
        ],
        [
            {"IS_UPPER": True, "LENGTH": {">=": 3}},
            {"LOWER": {"IN": ["dataset", "benchmark", "corpus"]}},
        ],
    ]
    matcher.add("DATASET", dataset_patterns)

    matches = matcher(doc)
    results: Dict[str, List[str]] = {"metrics": [], "architectures": [], "datasets": []}
    seen = set()

    for match_id, start, end in matches:
        span_text = doc[start:end].text.strip()
        label = nlp.vocab.strings[match_id]
        key = label.lower() + "s"
        if key in results and span_text.lower() not in seen:
            seen.add(span_text.lower())
            results[key].append(span_text)

    return results

CORE_FIELDS = [
    "objective",
    "abstract",
    "methodology",
    "datasets",
    "algorithms",
    "metrics",
    "results",
    "limitations",
    "future_work",
]

FIELD_DESCRIPTIONS = {
    "objective": "Primary research objective, hypothesis, or core problem statement",
    "abstract": "Verbatim abstract of the paper",
    "methodology": "Proposed technical approach, architecture, or theoretical framework",
    "datasets": "Datasets used for training, benchmarking, and experimental evaluation",
    "algorithms": "Key machine learning models, statistical methods, or algorithms implemented",
    "metrics": "Quantitative evaluation metrics measured (e.g. Accuracy, F1, BLEU, MAP)",
    "results": "Key quantitative experimental outcomes and comparative findings",
    "limitations": "Explicit author-declared limitations, boundary conditions, or caveats",
    "future_work": "Future research directions explicitly proposed by the authors",
}


_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2013": "-",
        "\u2014": "-",
        "\u00ad": "",
    }
)


def normalize_text_for_matching(text: str) -> str:
    """Normalizes ligatures, smart quotes, line-break hyphenation, whitespace, and casing."""
    if not text:
        return ""
    text = text.translate(_LIGATURE_MAP)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def _sliding_window_match(q_norm: str, p_tokens: List[str], threshold: float) -> bool:
    """Checks sliding contiguous word windows against the normalized quote using fuzz.ratio."""
    q_tokens = q_norm.split()
    n = len(q_tokens)
    if n == 0 or not p_tokens:
        return False
    if len(p_tokens) <= n:
        return fuzz.ratio(q_norm, " ".join(p_tokens)) >= threshold

    # Check exact quote token count first, then slight length adjustments
    lengths = [n]
    for delta in (1, 2):
        if n - delta >= 1:
            lengths.append(n - delta)
        if n + delta <= len(p_tokens):
            lengths.append(n + delta)

    for w_len in lengths:
        for start in range(0, len(p_tokens) - w_len + 1):
            window_str = " ".join(p_tokens[start : start + w_len])
            if fuzz.ratio(q_norm, window_str) >= threshold:
                return True
    return False


def verify_quote_against_page(
    quote: str,
    page_text: str,
    threshold: float = 90.0,
    min_tokens: int = 6,
) -> bool:
    """
    Verifies if an extracted evidence quote is faithfully grounded in the page text.
    Requires at least min_tokens tokens (default 6), rejects unordered bag-of-words hallucinations
    (no token_set_ratio), checks normalized exact substring first, and falls back to
    contiguous sliding-window fuzz.ratio >= 90.
    """
    if not quote or not quote.strip():
        return False
    if not page_text or not page_text.strip():
        return False

    effective_threshold = max(float(threshold), 90.0)
    q_norm = normalize_text_for_matching(quote)
    p_norm = normalize_text_for_matching(page_text)

    if len(q_norm.split()) < min_tokens:
        return False

    # 1. Exact normalized substring match
    if q_norm in p_norm:
        return True

    p_tokens = p_norm.split()

    # 2. Multi-clause quotes separated by ellipsis
    if "..." in quote or "…" in quote:
        parts = [p.strip() for p in re.split(r"\.{3,}|…", quote) if len(p.strip()) > 8]
        if parts:
            all_parts_matched = True
            for part in parts:
                part_norm = normalize_text_for_matching(part)
                if part_norm not in p_norm and not _sliding_window_match(
                    part_norm, p_tokens, effective_threshold
                ):
                    all_parts_matched = False
                    break
            if all_parts_matched:
                return True

    # 3. Contiguous sliding-window fuzzy match (preserves word order)
    return _sliding_window_match(q_norm, p_tokens, effective_threshold)


def build_extraction_context(
    paper_id: str,
    db: DatabaseManager,
    max_tokens: int = 4000,
) -> str:
    """
    Constructs a targeted prompt context from key paper sections,
    enclosed within security-delimited <documents> tags.
    """
    chunks = db.get_chunks(paper_id)
    if not chunks:
        # Fallback to page text if chunks not available
        pages = db.get_pages(paper_id)
        context_parts = []
        for p in pages[:6]:
            context_parts.append(f"[Page {p['page_number']}]:\n{p['text']}")
        inner_content = "\n\n".join(context_parts)
        return f"<documents>\n{inner_content}\n</documents>"

    # Prioritize key sections: Abstract, Introduction, Methods, Experiments, Results, Conclusion
    priority_sections = [
        "abstract",
        "introduction",
        "method",
        "methodology",
        "approach",
        "experiment",
        "results",
        "discussion",
        "limitation",
        "conclusion",
        "future work",
    ]

    # Sample balanced chunks across paper sections to avoid front-loading
    section_groups: Dict[str, list] = {}
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "reference" in sec:
            continue
        group = "other"
        for p in priority_sections:
            if p in sec:
                group = p
                break
        section_groups.setdefault(group, []).append(c)

    selected_chunks = []
    for group, group_chunks in section_groups.items():
        limit = 3 if group in ["method", "methodology", "approach", "experiment", "results"] else 2
        selected_chunks.extend(group_chunks[:limit])

    # Sort selected chunks in reading order
    selected_chunks.sort(key=lambda x: (x.get("page_start", 1), x.get("chunk_index", 0)))

    context_lines = []
    for c in selected_chunks:
        header = f"[Page {c['page_start']}, Section: {c['section_name']}]:"
        context_lines.append(f"{header}\n{c['text']}")

    inner_text = "\n\n---\n\n".join(context_lines)
    return f"<documents>\n{inner_text}\n</documents>"


def _compute_fallback_confidence(value: str, quote: str, verified: bool) -> float:
    """Computes evidence-dependent confidence for heuristic fallback extractions."""
    if value == "Not stated in paper" or not quote.strip():
        return 0.25
    tok_count = len(quote.split())
    base = 0.45 + min(0.25, tok_count * 0.015)
    if verified:
        base += 0.20
    return round(min(0.92, base), 2)


def _build_fallback_field(
    field_name: str,
    value: str,
    quote: str,
    page: int,
    source_section: str,
    page_map: Dict[int, str],
) -> ExtractedField:
    """Constructs a fallback ExtractedField with dynamic confidence and honest verification."""
    if value == "Not stated in paper":
        return ExtractedField(
            field_name=field_name,
            value="Not stated in paper",
            evidence_quote="",
            page=0,
            confidence=0.25,
            source_section="Unknown",
            verified=False,
            generation_mode="extractive_fallback",
            verification_note="Not stated",
        )
    if not quote.strip():
        return ExtractedField(
            field_name=field_name,
            value=value,
            evidence_quote="",
            page=page,
            confidence=0.35,
            source_section=source_section,
            verified=False,
            generation_mode="extractive_fallback",
            verification_note="No supporting quote",
        )
    is_ver = verify_quote_against_page(quote, page_map.get(page, ""))
    return ExtractedField(
        field_name=field_name,
        value=value,
        evidence_quote=quote,
        page=page,
        confidence=_compute_fallback_confidence(value, quote, is_ver),
        source_section=source_section,
        verified=is_ver,
        generation_mode="extractive_fallback",
        verification_note=None if is_ver else "Quote did not pass strict verification",
    )


def rule_based_fallback_extraction(
    paper_id: str,
    db: DatabaseManager,
) -> Dict[str, ExtractedField]:
    """
    Provides a grounded heuristic fallback extraction when an external LLM
    is unavailable, offline, or lacks an API key. Extracts directly from database pages/chunks.
    """
    paper = db.get_paper(paper_id)
    chunks = db.get_chunks(paper_id)
    pages = db.get_pages(paper_id)

    meta_json = {}
    if paper and paper.get("metadata_json"):
        try:
            meta_json = json.loads(paper["metadata_json"])
        except Exception:
            pass

    page_map = {p["page_number"]: p["text"] for p in pages}
    extractions: Dict[str, ExtractedField] = {}

    # 1. Abstract
    abstract_val = meta_json.get("abstract") or "Not stated in paper"
    abstract_quote = abstract_val[:300] if abstract_val != "Not stated in paper" else ""
    extractions["abstract"] = _build_fallback_field(
        "abstract", abstract_val, abstract_quote, 1, "Abstract", page_map
    )

    # 2. Objective
    obj_val, obj_quote, obj_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "abstract" in sec or "intro" in sec:
            for sentence in c["text"].split(". "):
                s_lower = sentence.lower()
                if any(w in s_lower for w in ["propose", "present", "investigate", "aims to", "we design", "focuses on"]):
                    obj_val = obj_quote = sentence.strip() + "."
                    obj_page = c["page_start"]
                    break
        if obj_quote:
            break
    extractions["objective"] = _build_fallback_field(
        "objective", obj_val, obj_quote, obj_page, "Introduction", page_map
    )

    # 3. Methodology
    meth_val, meth_quote, meth_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "method" in sec or "approach" in sec or "architecture" in sec:
            sentences = c["text"].split(". ")
            if sentences:
                meth_val = meth_quote = sentences[0].strip() + "."
                meth_page = c["page_start"]
                break
    extractions["methodology"] = _build_fallback_field(
        "methodology", meth_val, meth_quote, meth_page, "Methodology", page_map
    )

    # 4. Datasets
    data_val, data_quote, data_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "dataset" in sec or "experiment" in sec or "evaluation" in sec:
            for s in c["text"].split(". "):
                if any(w in s.lower() for w in ["dataset", "corpus", "benchmark", "evaluated on", "collected from"]):
                    data_val = data_quote = s.strip() + "."
                    data_page = c["page_start"]
                    break
        if data_quote:
            break
    extractions["datasets"] = _build_fallback_field(
        "datasets", data_val, data_quote, data_page, "Experiments", page_map
    )

    # 5. Algorithms
    algo_val, algo_quote, algo_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "method" in sec or "model" in sec or "algorithm" in sec:
            for s in c["text"].split(". "):
                if any(w in s.lower() for w in ["network", "transformer", "gnn", "model", "algorithm", "classifier", "encoder"]):
                    algo_val = algo_quote = s.strip() + "."
                    algo_page = c["page_start"]
                    break
        if algo_quote:
            break
    extractions["algorithms"] = _build_fallback_field(
        "algorithms", algo_val, algo_quote, algo_page, "Methodology", page_map
    )

    # 6. Metrics
    metr_val, metr_quote, metr_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "metric" in sec or "experiment" in sec or "evaluation" in sec or "results" in sec:
            for s in c["text"].split(". "):
                if any(w in s.lower() for w in ["accuracy", "f1", "precision", "recall", "mrr", "ndcg", "auc", "bleu", "rouge", "metric"]):
                    metr_val = metr_quote = s.strip() + "."
                    metr_page = c["page_start"]
                    break
        if metr_quote:
            break
    extractions["metrics"] = _build_fallback_field(
        "metrics", metr_val, metr_quote, metr_page, "Experiments", page_map
    )

    # 7. Results
    res_val, res_quote, res_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "result" in sec or "finding" in sec:
            for s in c["text"].split(". "):
                if any(w in s.lower() for w in ["achieve", "outperform", "%", "score", "statistically", "higher than"]):
                    res_val = res_quote = s.strip() + "."
                    res_page = c["page_start"]
                    break
        if res_quote:
            break
    extractions["results"] = _build_fallback_field(
        "results", res_val, res_quote, res_page, "Results", page_map
    )

    # 8. Limitations
    lim_val, lim_quote, lim_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "limitation" in sec or "discussion" in sec or "threat" in sec:
            for s in c["text"].split(". "):
                if any(w in s.lower() for w in ["limit", "constraint", "bottleneck", "drawback", "computational cost", "threat to validity"]):
                    lim_val = lim_quote = s.strip() + "."
                    lim_page = c["page_start"]
                    break
        if lim_quote:
            break
    extractions["limitations"] = _build_fallback_field(
        "limitations", lim_val, lim_quote, lim_page, "Limitations", page_map
    )

    # 9. Future Work
    fut_val, fut_quote, fut_page = "Not stated in paper", "", 1
    for c in chunks:
        sec = c.get("section_name", "").lower()
        if "future" in sec or "conclusion" in sec:
            for s in c["text"].split(". "):
                if any(w in s.lower() for w in ["future work", "in the future", "intend to", "plan to", "promising direction", "we will explore"]):
                    fut_val = fut_quote = s.strip() + "."
                    fut_page = c["page_start"]
                    break
        if fut_quote:
            break
    extractions["future_work"] = _build_fallback_field(
        "future_work", fut_val, fut_quote, fut_page, "Future Work", page_map
    )

    return extractions


def extract_paper_components(
    paper_id: str,
    db: DatabaseManager,
    force_refresh: bool = False,
) -> Dict[str, ExtractedField]:
    """
    Orchestrates grounded structured extraction for an academic paper:
    1. Checks if extractions already exist in database unless force_refresh is True.
    2. Builds targeted context with physical page citations.
    3. Calls LLM with strict schema output (or falls back to grounded rule extraction).
    4. Verifies all extracted evidence quotes against actual page text.
    5. Saves all fields to the database and returns the dictionary of ExtractedField objects.
    """
    if not force_refresh:
        existing = db.get_extractions(paper_id)
        if existing and len(existing) >= 5:
            active_model = getattr(settings, f"{settings.llm_provider}_model", settings.gemini_model)
            stale = any(
                (not data.get("user_override"))
                and (
                    data.get("prompt_version") != PROMPTS_VERSION
                    or data.get("verifier_version") != VERIFIER_VERSION
                    or (
                        data.get("generation_mode") == "llm"
                        and data.get("model_name") is not None
                        and data.get("model_name") != active_model
                    )
                )
                for data in existing.values()
            )
            if stale:
                logger.info(
                    f"Extraction cache stale for paper {paper_id} (prompt/model/verifier version changed); re-extracting."
                )
            else:
                logger.info(f"Loaded existing extractions for paper {paper_id}")
                result = {}
                for name, data in existing.items():
                    mode = data.get("generation_mode") or "llm"
                    if mode not in ("llm", "extractive_fallback"):
                        mode = "llm"
                    result[name] = ExtractedField(
                        field_name=name,
                        value=data["value"],
                        evidence_quote=data["evidence_quote"] or "",
                        page=data["page_number"] or 0,
                        confidence=data["confidence"] or 1.0,
                        source_section=data["source_section"],
                        verified=bool(data["verified"]),
                        user_override=bool(data["user_override"]),
                        generation_mode=mode,
                        verification_note=data.get("verification_note"),
                        prompt_version=data.get("prompt_version"),
                        model_name=data.get("model_name"),
                        verifier_version=data.get("verifier_version"),
                    )
                return result

    # Build prompt context
    context = build_extraction_context(paper_id, db)
    pages = db.get_pages(paper_id)
    page_map = {p["page_number"]: p["text"] for p in pages}

    extraction_results: Dict[str, ExtractedField] = {}
    used_model_name = getattr(settings, f"{settings.llm_provider}_model", settings.gemini_model)

    try:
        client = get_llm_client()
        raw_model = getattr(client, "model_name", None)
        if isinstance(raw_model, str) and raw_model.strip():
            used_model_name = raw_model.strip()
        user_prompt = (
            f"Analyze the following research paper excerpts and extract the 9 structured research components.\n\n"
            f"{context}\n\n"
            f"Remember: Output strictly in JSON conforming to the StructuredPaperExtraction schema.\n"
            f"Every field must include: value, evidence_quote, page, confidence, and source_section."
        )

        structured_output = client.generate_structured(
            prompt=user_prompt,
            schema=StructuredPaperExtraction,
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            temperature=0.0,
        )

        if structured_output:
            for field_name in CORE_FIELDS:
                field: ExtractedField = getattr(structured_output, field_name)
                field.generation_mode = "llm"
                field.prompt_version = PROMPTS_VERSION
                field.model_name = used_model_name
                field.verifier_version = VERIFIER_VERSION
                if field.value == "Not stated in paper":
                    field.verified = False
                    field.verification_note = "Not stated"
                elif not field.evidence_quote.strip():
                    field.verified = False
                    field.verification_note = "No supporting quote"
                else:
                    page_text = page_map.get(field.page, "")
                    field.verified = verify_quote_against_page(field.evidence_quote, page_text)
                    if not field.verified:
                        for alt_p_num, alt_text in page_map.items():
                            if alt_p_num != field.page and verify_quote_against_page(field.evidence_quote, alt_text):
                                logger.info(
                                    f"Relocated quote for '{field_name}' in paper {paper_id} from page {field.page} to page {alt_p_num}"
                                )
                                field.page = alt_p_num
                                field.verified = True
                                field.verification_note = f"Quote located on page {alt_p_num}"
                                break
                        if not field.verified:
                            field.verification_note = "Quote did not match cited or other pages"
                extraction_results[field_name] = field

    except Exception as err:
        logger.warning(f"LLM structured extraction unavailable or failed ({err}). Using grounded heuristic extraction.")
        extraction_results = rule_based_fallback_extraction(paper_id, db)

    # If LLM didn't return all fields, fill in with fallback
    if len(extraction_results) < len(CORE_FIELDS):
        fallback = rule_based_fallback_extraction(paper_id, db)
        for name, field in fallback.items():
            if name not in extraction_results:
                extraction_results[name] = field

    # Ensure version stamps on all stored fields
    for _field_name, field in extraction_results.items():
        if not field.prompt_version:
            field.prompt_version = PROMPTS_VERSION
        if not field.model_name:
            field.model_name = "extractive_fallback" if field.generation_mode == "extractive_fallback" else used_model_name
        if not field.verifier_version:
            field.verifier_version = VERIFIER_VERSION
        db.insert_or_update_extraction(paper_id, field)

    logger.info(f"Completed and stored extractions for paper {paper_id}")
    return extraction_results
