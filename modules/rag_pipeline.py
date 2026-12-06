"""
Conversational RAG pipeline for ResearchLens AI.
Orchestrates multi-turn query rewriting, hybrid passage retrieval, prompt injection defense,
grounded LLM synthesis with inline citations [Paper N, p. X], and claim verification.
"""

import json
import logging
from typing import Dict, List, Optional, Tuple

from core.config import settings
from core.llm import get_llm_client
from core.llm.prompts import QUERY_REWRITE_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT
from core.schemas import Citation, RAGAnswerEnvelope, RAGResponse, SearchResult
from database.db_manager import DatabaseManager
from modules.citation_verifier import (
    compute_support_score,
    split_claims,
    verify_claims,
)
from modules.hybrid_search import hybrid_search

logger = logging.getLogger("researchlens.rag")


def rewrite_user_query(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Reformulates follow-up conversational queries into standalone, keyword-rich search queries.
    If no history exists or LLM is offline, returns the query unchanged.
    """
    if not chat_history or len(chat_history) < 2:
        return query

    # Build brief conversation history
    history_snippets = []
    for msg in chat_history[-4:]:
        role = msg.get("role", "user").capitalize()
        content = msg.get("content", "").strip()
        history_snippets.append(f"{role}: {content}")
    history_text = "\n".join(history_snippets)

    prompt = (
        f"Conversation History:\n{history_text}\n\n"
        f"Latest Follow-up Question: {query}\n\n"
        f"Reformulated Standalone Query:"
    )

    try:
        client = get_llm_client()
        rewritten = client.generate(
            prompt=prompt,
            system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=100,
        )
        if rewritten and len(rewritten.strip()) > 3:
            logger.info(f"Rewrote query '{query}' -> '{rewritten.strip()}'")
            return rewritten.strip()
    except Exception as err:
        logger.debug(f"Query rewrite skipped ({err}); using raw query.")

    return query


def format_grounding_documents(
    chunks: List[SearchResult],
    collection_id: Optional[str] = None,
    db: Optional[DatabaseManager] = None,
    paper_number_map: Optional[Dict[int, str]] = None,
) -> Tuple[str, Dict[int, str], List[Citation]]:
    """
    Formats retrieved SearchResult chunks into security-delimited <documents> XML block.
    Uses stable per-collection paper numbers from the database when available so Paper N
    stays consistent across chat turns; falls back to sequential ordering otherwise.
    """
    id_to_num: Dict[str, int] = {}
    paper_num_map: Dict[int, str] = {}

    if paper_number_map:
        paper_num_map = dict(paper_number_map)
        id_to_num = {pid: num for num, pid in paper_num_map.items()}
    elif db is not None and collection_id:
        id_to_num = db.get_collection_paper_numbers(collection_id)
        paper_num_map = {num: pid for pid, num in id_to_num.items()}

    # Ensure every retrieved chunk's paper_id has an assigned number
    next_num = max(paper_num_map.keys(), default=0) + 1
    for c in chunks:
        if c.paper_id not in id_to_num:
            id_to_num[c.paper_id] = next_num
            paper_num_map[next_num] = c.paper_id
            next_num += 1

    doc_blocks = []
    citations: List[Citation] = []

    for c in chunks:
        p_num = id_to_num[c.paper_id]
        doc_header = f'paper="Paper {p_num}: {c.paper_title}" page="{c.page_start}" section="{c.section_name}"'
        doc_blocks.append(f"<document {doc_header}>\n{c.text}\n</document>")

        citations.append(
            Citation(
                paper_id=c.paper_id,
                paper_title=c.paper_title,
                page_number=c.page_start,
                section_name=c.section_name,
                snippet=c.text[:200] + ("..." if len(c.text) > 200 else ""),
            )
        )

    documents_xml = "<documents>\n" + "\n\n".join(doc_blocks) + "\n</documents>"
    return documents_xml, paper_num_map, citations


def _passes_relevance_gate(retrieved_chunks: List[SearchResult]) -> bool:
    """
    Checks whether retrieved passages clear minimum Cross-Encoder or dense relevance thresholds.
    Returns False (triggering insufficient-evidence refusal) when retrieval scores are too weak.
    """
    if not retrieved_chunks:
        return False

    rerank_scores = [c.rerank_score for c in retrieved_chunks if c.rerank_score is not None]
    dense_scores = [c.dense_score for c in retrieved_chunks if c.dense_score is not None]

    best_rerank = max(rerank_scores) if rerank_scores else None
    best_dense = max(dense_scores) if dense_scores else None

    if best_rerank is not None:
        if best_rerank < settings.min_rerank_score and (
            best_dense is None or best_dense < settings.min_dense_score
        ):
            return False
    elif best_dense is not None and best_dense < settings.min_dense_score:
        return False

    return True


def _build_paper_legend(
    chunks: List[SearchResult],
    paper_num_map: Dict[int, str],
    db: Optional[DatabaseManager],
    collection_id: str,
) -> Dict[int, str]:
    """Builds a stable {Paper N: Paper Title} legend for display in chat and exports."""
    id_to_title = {c.paper_id: c.paper_title for c in chunks}
    if db is not None and collection_id:
        for p in db.list_papers(collection_id):
            id_to_title.setdefault(p["id"], p.get("title") or p.get("filename") or "Unknown Paper")
    legend: Dict[int, str] = {}
    for num, pid in sorted(paper_num_map.items()):
        if pid in id_to_title:
            legend[num] = id_to_title[pid]
    return legend


def answer_research_question(
    query: str,
    collection_id: str,
    paper_ids: Optional[List[str]] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    top_k: int = 5,
    db: Optional[DatabaseManager] = None,
) -> RAGResponse:
    """
    Executes an end-to-end grounded RAG turn:
    1. Reformulates query using conversation history.
    2. Performs hybrid search + cross-encoder reranking across collection papers.
    3. Applies retrieval relevance gate (returns insufficient evidence without LLM if weak).
    4. Constructs XML-bounded prompt enforcing inline [Paper N, p. X] citations & JSON envelope.
    5. Calls LLM (or sets generation_mode='extractive_fallback' when LLM is offline/unavailable).
    6. Runs sentence-level + numeric citation verification layer on every sentence claim.
    """
    if db is None:
        db = DatabaseManager()

    # 1. Query rewriting
    search_query = rewrite_user_query(query, chat_history)

    # 2. Hybrid retrieval
    retrieved_chunks = hybrid_search(
        query=search_query,
        collection_id=collection_id,
        paper_ids=paper_ids,
        top_k=top_k,
        db=db,
    )

    # 3. Format stable paper mapping & legend
    docs_xml, paper_num_map, citations = format_grounding_documents(
        retrieved_chunks,
        collection_id=collection_id,
        db=db,
    )
    paper_legend = _build_paper_legend(retrieved_chunks, paper_num_map, db, collection_id)

    # 4. Pre-LLM relevance gate (zero evidence or weak scores)
    if not _passes_relevance_gate(retrieved_chunks):
        insufficient_msg = (
            "The uploaded papers do not contain sufficient evidence to answer this question. "
            "Missing information: Retrieved passages did not meet minimum relevance thresholds."
        )
        return RAGResponse(
            query=query,
            answer=insufficient_msg,
            citations=citations,
            verifications=[],
            overall_support_score=0.0,
            insufficient_evidence=True,
            generation_mode="llm",
            paper_legend=paper_legend,
        )

    # 5. Synthesize answer via structured JSON envelope (with plain-text fallback)
    user_prompt = (
        f"Answer the following academic research question based strictly on the provided documents.\n\n"
        f"{docs_xml}\n\n"
        f"Question: {query}\n\n"
        f"Respond strictly with JSON containing: "
        f'{{"answerable": true/false, "answer": "answer with inline [Paper N, p. X] citations", "missing": "what is missing if answerable is false"}}.'
    )

    generated_answer = ""
    envelope_answerable: Optional[bool] = None
    envelope_missing = ""
    generation_mode = "llm"

    try:
        client = get_llm_client()
        envelope = client.generate_structured(
            prompt=user_prompt,
            schema=RAGAnswerEnvelope,
            system_prompt=RAG_SYSTEM_PROMPT,
            temperature=0.1,
        )
        if envelope is not None:
            envelope_answerable = envelope.answerable
            envelope_missing = envelope.missing.strip()
            generated_answer = envelope.answer.strip()
    except Exception as struct_err:
        logger.debug(f"Structured JSON envelope generation skipped ({struct_err}); trying text generation.")
        try:
            client = get_llm_client()
            raw_text = client.generate(
                prompt=user_prompt,
                system_prompt=RAG_SYSTEM_PROMPT,
                temperature=0.1,
                max_tokens=600,
            )
            raw_clean = (raw_text or "").strip()
            if raw_clean.startswith("{") and raw_clean.endswith("}"):
                parsed = json.loads(raw_clean)
                envelope_answerable = parsed.get("answerable")
                envelope_missing = str(parsed.get("missing", "")).strip()
                generated_answer = str(parsed.get("answer", "")).strip()
            else:
                generated_answer = raw_clean
        except Exception as err:
            logger.warning(f"LLM generation unavailable ({err}); constructing grounded fallback answer.")
            generation_mode = "extractive_fallback"

    if envelope_answerable is False:
        missing_detail = envelope_missing or "The retrieved excerpts do not contain the required details."
        generated_answer = (
            f"The uploaded papers do not contain sufficient evidence to answer this question. "
            f"Missing information: {missing_detail}"
        )

    # Grounded fallback if LLM offline / empty
    if not generated_answer or not generated_answer.strip():
        generation_mode = "extractive_fallback"
        top_c = retrieved_chunks[0]
        p_num = next((num for num, pid in paper_num_map.items() if pid == top_c.paper_id), 1)
        generated_answer = (
            f"Based on {top_c.paper_title}, {top_c.text.strip()[:300]}... "
            f"[Paper {p_num}, p. {top_c.page_start}]."
        )

    # 6. Check for explicit insufficient evidence response
    insufficient = (
        envelope_answerable is False
        or "do not contain sufficient evidence" in generated_answer.lower()
    )

    # 7. Split into claims and verify citations
    claims = split_claims(generated_answer)
    verifications = verify_claims(
        claims=claims,
        retrieved_chunks=retrieved_chunks,
        paper_number_map=paper_num_map,
    )
    support_score = compute_support_score(verifications)

    return RAGResponse(
        query=query,
        answer=generated_answer,
        citations=citations,
        verifications=verifications,
        overall_support_score=support_score,
        insufficient_evidence=insufficient,
        generation_mode=generation_mode,
        paper_legend=paper_legend,
    )
