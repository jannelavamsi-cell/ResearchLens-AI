"""Hybrid search ported from ResearchMind: SQLite FTS5 (BM25) + Gemini
embeddings cosine similarity + Reciprocal Rank Fusion + lexical rerank."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np

from .config import get_settings
from .db import DBManager
from .gemini import Gemini, get_gemini_client
from .schemas import SearchResult


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1]


def _lexical_cosine(query: str, docs: list[str]) -> list[float]:
    """Offline TF-IDF cosine fallback when Gemini embeddings are unavailable."""
    q_toks = _tokens(query)
    if not q_toks or not docs:
        return [0.0] * len(docs)
    doc_toks = [_tokens(d) for d in docs]
    n_docs = len(docs)
    df: Counter[str] = Counter()
    for toks in doc_toks:
        df.update(set(toks))
    idf = {t: math.log((1 + n_docs) / (1 + df[t])) + 1.0 for t in df}

    def vec(toks: list[str]) -> dict[str, float]:
        tf = Counter(toks)
        total = max(1, len(toks))
        return {t: (c / total) * idf.get(t, 1.0) for t, c in tf.items()}

    qv = vec(q_toks)
    qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    scores: list[float] = []
    for toks in doc_toks:
        dv = vec(toks)
        dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
        dot = sum(qv[t] * dv.get(t, 0.0) for t in qv)
        scores.append(dot / (qnorm * dnorm))
    return scores


def _phrase_rerank_score(query: str, text: str, base_score: float) -> float:
    q_toks = _tokens(query)
    if not q_toks:
        return base_score
    low = text.lower()
    t_set = set(_tokens(text))
    overlap = sum(1 for t in q_toks if t in t_set) / len(q_toks)
    phrase_bonus = 0.25 if query.strip().lower() in low else 0.0
    return round(min(1.0, 0.55 * overlap + phrase_bonus + min(0.25, base_score * 5.0)), 4)


def _filter_rows(
    rows: list[dict[str, Any]],
    filter_paper_id: str | None = None,
    filter_section: str | None = None,
) -> list[dict[str, Any]]:
    out = [r for r in rows if r.get("section_name") != "References"]
    if filter_paper_id:
        out = [r for r in out if r.get("paper_id") == filter_paper_id]
    if filter_section:
        sec_low = filter_section.lower()
        out = [r for r in out if sec_low in (r.get("section_name") or "").lower()]
    return out


def _to_search_result(
    row: dict[str, Any],
    dense_score: float | None = None,
    bm25_score: float | None = None,
    rrf_score: float | None = None,
    rerank_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        chunk_id=str(row["id"]),
        paper_id=str(row["paper_id"]),
        paper_title=str(row.get("paper_title") or "Untitled Paper"),
        section_name=str(row.get("section_name") or "General"),
        page_start=int(row.get("page_start") or 1),
        page_end=int(row.get("page_end") or row.get("page_start") or 1),
        text=str(row.get("text") or ""),
        dense_score=dense_score,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


def hybrid_search(
    query: str,
    db: DBManager,
    gem: Gemini | None = None,
    collection_id: str | None = None,
    paper_ids: list[str] | None = None,
    top_k: int = 8,
    filter_paper_id: str | None = None,
    filter_section: str | None = None,
    mode: str = "hybrid",
    enable_reranker: bool = True,
) -> list[SearchResult]:
    """Unified search supporting 'hybrid', 'dense', and 'bm25' modes."""
    target_pids = [filter_paper_id] if filter_paper_id else paper_ids
    rows = _filter_rows(
        db.get_all_chunks(collection_id=collection_id, paper_ids=target_pids, with_embeddings=True),
        filter_paper_id=filter_paper_id,
        filter_section=filter_section,
    )
    if not rows:
        return []
    by_id = {str(r["id"]): r for r in rows}

    # --- BM25 (SQLite FTS5 with in-memory fallback)
    bm25_scores: dict[str, float] = {}
    bm25_rank: dict[str, int] = {}
    if mode in ("hybrid", "bm25"):
        fts_hits = db.fts_search(query, collection_id=collection_id, paper_ids=target_pids, limit=80)
        fts_filtered = [(cid, sc) for cid, sc in fts_hits if cid in by_id]
        if not fts_filtered:
            lex = _lexical_cosine(query, [r["text"] for r in rows])
            pairs = sorted(
                ((str(r["id"]), sc) for r, sc in zip(rows, lex, strict=True) if sc > 0),
                key=lambda x: -x[1],
            )
            fts_filtered = pairs[:60]
        for rank, (cid, sc) in enumerate(fts_filtered):
            bm25_rank[cid] = rank
            bm25_scores[cid] = float(sc)

    # --- Dense (Gemini embeddings + NumPy cosine similarity, or TF-IDF cosine fallback)
    vec_scores: dict[str, float] = {}
    vec_rank: dict[str, int] = {}
    if mode in ("hybrid", "dense"):
        gem_client = gem if gem is not None else get_gemini_client()
        with_vec = [r for r in rows if r.get("vec") is not None]
        used_gemini_vec = False
        if gem_client is not None and with_vec:
            try:
                q_vec = gem_client.embed_query(query)
                mat = np.vstack([r["vec"] for r in with_vec])
                if mat.shape[1] == q_vec.shape[0]:
                    sims = mat @ q_vec
                    order = np.argsort(-sims)[:80]
                    for rank, idx in enumerate(order):
                        cid = str(with_vec[int(idx)]["id"])
                        vec_rank[cid] = rank
                        vec_scores[cid] = float(sims[int(idx)])
                    used_gemini_vec = True
            except Exception:
                used_gemini_vec = False
        if not used_gemini_vec:
            lex = _lexical_cosine(query, [r["text"] for r in rows])
            pairs = sorted(((str(r["id"]), sc) for r, sc in zip(rows, lex, strict=True)), key=lambda x: -x[1])
            for rank, (cid, sc) in enumerate(pairs[:80]):
                if sc > 0 or mode == "dense":
                    vec_rank[cid] = rank
                    vec_scores[cid] = float(sc)

    # --- Mode dispatch
    if mode == "bm25":
        ordered = sorted(bm25_scores.items(), key=lambda x: -x[1])[:top_k]
        return [_to_search_result(by_id[cid], bm25_score=sc) for cid, sc in ordered if cid in by_id]

    if mode == "dense":
        ordered = sorted(vec_scores.items(), key=lambda x: -x[1])[:top_k]
        return [_to_search_result(by_id[cid], dense_score=sc) for cid, sc in ordered if cid in by_id]

    # --- RRF fusion (k=60)
    k = 60
    fused: dict[str, float] = {}
    for cid, r in bm25_rank.items():
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + r)
    for cid, r in vec_rank.items():
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + r)

    if not fused:
        return [_to_search_result(r, rrf_score=0.0) for r in rows[:top_k]]

    candidates = sorted(fused.items(), key=lambda x: -x[1])[: max(top_k * 3, 20)]
    if enable_reranker:
        scored = [
            (cid, rrf, _phrase_rerank_score(query, by_id[cid]["text"], rrf))
            for cid, rrf in candidates
            if cid in by_id
        ]
        scored.sort(key=lambda x: -x[2])
        return [
            _to_search_result(
                by_id[cid],
                dense_score=vec_scores.get(cid),
                bm25_score=bm25_scores.get(cid),
                rrf_score=rrf,
                rerank_score=rer,
            )
            for cid, rrf, rer in scored[:top_k]
        ]

    return [
        _to_search_result(
            by_id[cid],
            dense_score=vec_scores.get(cid),
            bm25_score=bm25_scores.get(cid),
            rrf_score=rrf,
        )
        for cid, rrf in candidates[:top_k]
        if cid in by_id
    ]


def ensure_chunk_embeddings(db: DBManager, collection_id: str, gem: Gemini | None = None) -> int:
    """Compute and persist missing chunk embeddings via Gemini when an API key is configured."""
    gem_client = gem or get_gemini_client(get_settings())
    if gem_client is None:
        return 0
    rows = db.get_all_chunks(collection_id=collection_id, with_embeddings=True)
    missing = [r for r in rows if r.get("vec") is None]
    if not missing:
        return 0
    vecs = gem_client.embed([r["text"] for r in missing])
    db.update_chunks_embeddings({str(r["id"]): v for r, v in zip(missing, vecs, strict=True)})
    return len(missing)


def format_context(hits: list[SearchResult], max_chars: int = 24000) -> str:
    """Format retrieved chunks into numbered evidence blocks for LLM prompts."""
    parts: list[str] = []
    total = 0
    for i, h in enumerate(hits, 1):
        head = f"[{i}] Document: {h.paper_title} | page {h.page_start} | section: {h.section_name}"
        block = f"{head}\n{h.text}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n---\n".join(parts)


# ---- Engine classes compatible with 3_Smart_Search.py ----
class BM25SearchEngine:
    def __init__(self, db: DBManager | None = None):
        self.db = db or DBManager()
        self._chunks: dict[str, list[dict[str, Any]]] = {}

    def index_chunks(self, collection_id: str, chunks: list[dict[str, Any]]) -> None:
        self._chunks[collection_id] = list(chunks)
        return None

    def search(
        self,
        collection_id: str,
        query: str,
        top_k: int = 5,
        filter_paper_id: str | None = None,
        filter_section: str | None = None,
    ) -> list[SearchResult]:
        return hybrid_search(
            query=query,
            db=self.db,
            collection_id=collection_id,
            top_k=top_k,
            filter_paper_id=filter_paper_id,
            filter_section=filter_section,
            mode="bm25",
            enable_reranker=False,
        )


class SemanticSearchEngine:
    def __init__(self, db: DBManager | None = None):
        self.db = db or DBManager()

    def rebuild_index(self, collection_id: str, chunks: list[dict[str, Any]]) -> None:
        ensure_chunk_embeddings(self.db, collection_id)

    def search(
        self,
        collection_id: str,
        query: str,
        top_k: int = 5,
        filter_paper_id: str | None = None,
        filter_section: str | None = None,
    ) -> list[SearchResult]:
        return hybrid_search(
            query=query,
            db=self.db,
            collection_id=collection_id,
            top_k=top_k,
            filter_paper_id=filter_paper_id,
            filter_section=filter_section,
            mode="dense",
            enable_reranker=False,
        )


class CrossEncoderReranker:
    """Lexical + concept overlap reranker (CPU-friendly, zero heavy weights)."""

    def rerank(self, query: str, hits: list[SearchResult]) -> list[SearchResult]:
        for h in hits:
            h.rerank_score = _phrase_rerank_score(query, h.text, h.rrf_score or 0.0)
        return sorted(hits, key=lambda h: -(h.rerank_score or 0.0))


class HybridSearchEngine:
    def __init__(
        self,
        semantic_engine: SemanticSearchEngine | None = None,
        bm25_engine: BM25SearchEngine | None = None,
        reranker: CrossEncoderReranker | None = None,
        db: DBManager | None = None,
    ):
        self.db = db or (semantic_engine.db if semantic_engine else DBManager())
        self.semantic = semantic_engine
        self.bm25 = bm25_engine
        self.reranker = reranker

    def search(
        self,
        collection_id: str,
        query: str,
        top_k: int = 5,
        filter_paper_id: str | None = None,
        filter_section: str | None = None,
        enable_reranker: bool = True,
        **kwargs,
    ) -> list[SearchResult]:
        return hybrid_search(
            query=query,
            db=self.db,
            collection_id=collection_id,
            top_k=top_k,
            filter_paper_id=filter_paper_id,
            filter_section=filter_section,
            mode="hybrid",
            enable_reranker=enable_reranker,
        )
