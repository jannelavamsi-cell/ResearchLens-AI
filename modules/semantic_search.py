"""
Dense vector semantic search engine for ResearchLens AI using FAISS.
Manages disk-persisted IndexFlatIP indices per collection with incremental indexing.
"""

import json
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import faiss

from core.config import settings
from core.logging_config import get_logger
from core.schemas import SearchResult
from modules.embeddings import EmbeddingEngine

logger = get_logger("semantic_search")

_ACTIVE_SEMANTIC_ENGINES: "weakref.WeakSet[SemanticSearchEngine]" = weakref.WeakSet()


class SemanticSearchEngine:
    """Manages FAISS inner product indices and vector retrieval per collection."""

    def __init__(self, index_dir: Optional[str] = None) -> None:
        self.index_dir = Path(index_dir or settings.index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = EmbeddingEngine()
        self._indices: Dict[str, faiss.Index] = {}
        self._metadata: Dict[str, List[Dict[str, Any]]] = {}
        _ACTIVE_SEMANTIC_ENGINES.add(self)

    def invalidate_collection(self, collection_id: str) -> None:
        """Clears cached FAISS index and metadata for a collection so disk state is reloaded."""
        self._indices.pop(collection_id, None)
        self._metadata.pop(collection_id, None)

    def _index_path(self, collection_id: str) -> Path:
        return self.index_dir / f"{collection_id}.faiss"

    def _meta_path(self, collection_id: str) -> Path:
        return self.index_dir / f"{collection_id}.meta.json"

    def _info_path(self, collection_id: str) -> Path:
        return self.index_dir / f"{collection_id}.info.json"

    def _load_info(self, collection_id: str) -> Optional[Dict[str, Any]]:
        info_file = self._info_path(collection_id)
        if info_file.exists():
            try:
                with open(info_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def _load_or_create(self, collection_id: str, dim: Optional[int] = None) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
        """Loads FAISS index and metadata from disk, or initializes an empty IndexFlatIP with dynamic dimension."""
        actual_dim = dim if dim is not None else self.embedder.get_dimension()
        if collection_id in self._indices:
            idx = self._indices[collection_id]
            if idx.d == actual_dim:
                return idx, self._metadata[collection_id]
            logger.warning(
                f"In-memory FAISS dimension mismatch for {collection_id} (index={idx.d}, model={actual_dim}); resetting cache."
            )
            self.invalidate_collection(collection_id)

        idx_file = self._index_path(collection_id)
        meta_file = self._meta_path(collection_id)

        if idx_file.exists() and meta_file.exists():
            try:
                index = faiss.read_index(str(idx_file))
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                info = self._load_info(collection_id)
                stored_model = info.get("model_name") if isinstance(info, dict) else None
                if index.d != actual_dim or (stored_model and stored_model != self.embedder.model_name):
                    logger.warning(
                        f"FAISS model/dimension mismatch for {collection_id} "
                        f"(stored=({stored_model}, {index.d}d), current=({self.embedder.model_name}, {actual_dim}d)). "
                        "Rebuilding index automatically."
                    )
                    if meta:
                        self.rebuild_index(collection_id, meta)
                        return self._indices[collection_id], self._metadata[collection_id]
                else:
                    self._indices[collection_id] = index
                    self._metadata[collection_id] = meta
                    logger.debug(f"Loaded FAISS index for {collection_id} with {index.ntotal} vectors ({index.d}d).")
                    return index, meta
            except Exception as e:
                logger.warning(f"Failed to load existing index for {collection_id}: {e}. Creating new.")

        # Initialize fresh index with dynamic model dimension
        index = faiss.IndexFlatIP(actual_dim)
        meta: List[Dict[str, Any]] = []
        self._indices[collection_id] = index
        self._metadata[collection_id] = meta
        return index, meta

    def _save(self, collection_id: str) -> None:
        """Saves active FAISS index, chunk metadata, and model/dimension info to disk."""
        if collection_id in self._indices:
            idx_file = self._index_path(collection_id)
            meta_file = self._meta_path(collection_id)
            info_file = self._info_path(collection_id)
            idx = self._indices[collection_id]
            faiss.write_index(idx, str(idx_file))
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(self._metadata[collection_id], f, indent=2)
            with open(info_file, "w", encoding="utf-8") as f:
                json.dump({"model_name": self.embedder.model_name, "dimension": int(idx.d)}, f, indent=2)
            logger.debug(f"Saved FAISS index for {collection_id} to disk.")

    def index_chunks(self, collection_id: str, chunks: List[Dict[str, Any]]) -> None:
        """Embeds and appends a list of chunks to the collection's FAISS index."""
        if not chunks:
            return

        index, meta = self._load_or_create(collection_id)
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed_texts(texts)

        index.add(embeddings)
        meta.extend(chunks)
        self._save(collection_id)
        logger.info(f"Indexed {len(chunks)} chunks into FAISS for collection {collection_id}.")

    def rebuild_index(self, collection_id: str, all_chunks: List[Dict[str, Any]]) -> None:
        """Completely rebuilds the FAISS index for a collection from scratch using current model dimension."""
        dim = self.embedder.get_dimension()
        index = faiss.IndexFlatIP(dim)
        meta: List[Dict[str, Any]] = []

        if all_chunks:
            texts = [c["text"] for c in all_chunks]
            embeddings = self.embedder.embed_texts(texts)
            index.add(embeddings)
            meta.extend(all_chunks)

        self._indices[collection_id] = index
        self._metadata[collection_id] = meta
        self._save(collection_id)
        for eng in list(_ACTIVE_SEMANTIC_ENGINES):
            if eng is not self and eng.index_dir.resolve() == self.index_dir.resolve():
                eng.invalidate_collection(collection_id)
        logger.info(f"Rebuilt FAISS index for {collection_id} with {len(all_chunks)} chunks ({dim}d).")

    def search(
        self,
        collection_id: str,
        query: str,
        top_k: int = 15,
        filter_paper_id: Optional[str] = None,
        filter_section: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Performs inner-product (cosine) search against the collection vector index.
        Returns top_k SearchResult objects with dense_score.
        """
        index, meta = self._load_or_create(collection_id)
        if index.ntotal != len(meta):
            logger.warning(
                f"FAISS vector/meta count mismatch for {collection_id} (ntotal={index.ntotal}, meta={len(meta)}); rebuilding."
            )
            from database.db_manager import DatabaseManager
            db = DatabaseManager()
            self.rebuild_index(collection_id, db.get_all_chunks(collection_id))
            index, meta = self._load_or_create(collection_id)

        if index.ntotal == 0 or not meta:
            idx_file = self._index_path(collection_id)
            if not idx_file.exists():
                from database.db_manager import DatabaseManager
                db = DatabaseManager()
                all_chunks = db.get_all_chunks(collection_id)
                if all_chunks:
                    self.rebuild_index(collection_id, all_chunks)
                    index, meta = self._load_or_create(collection_id)
                else:
                    return []
            else:
                return []

        query_vec = self.embedder.embed_query(query)

        # When filters are set, search the full index pool so matching chunks aren't truncated
        has_filter = bool(filter_paper_id or filter_section)
        search_k = index.ntotal if has_filter else min(top_k * 3, index.ntotal)
        scores, indices = index.search(query_vec, search_k)

        results: List[SearchResult] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0 or idx >= len(meta):
                continue

            chunk = meta[idx]

            # Apply filters if specified
            if filter_paper_id and chunk.get("paper_id") != filter_paper_id:
                continue
            if filter_section and chunk.get("section_name", "").lower() != filter_section.lower():
                continue

            results.append(
                SearchResult(
                    chunk_id=chunk["id"],
                    paper_id=chunk["paper_id"],
                    paper_title=chunk.get("paper_title", "Unknown Title"),
                    section_name=chunk["section_name"],
                    page_start=chunk["page_start"],
                    page_end=chunk["page_end"],
                    text=chunk["text"],
                    dense_score=float(score),
                )
            )

            if len(results) >= top_k:
                break

        return results
