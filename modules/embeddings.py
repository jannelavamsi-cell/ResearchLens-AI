"""
Dense vector embedding module for ResearchLens AI.
Wraps SentenceTransformers with L2-normalized BAAI/bge-small-en-v1.5 embeddings
for inner-product cosine similarity search.
"""

from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from core.config import settings
from core.logging_config import get_logger

logger = get_logger("embeddings")

_model_instance: Optional[SentenceTransformer] = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy loader for SentenceTransformer singleton with clear offline-missing-model error."""
    global _model_instance
    if _model_instance is None:
        model_name = settings.embedding_model_name
        device = settings.embedding_device
        logger.info(f"Loading embedding model '{model_name}' on device '{device}'...")
        try:
            _model_instance = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=settings.offline_mode,
            )
        except Exception as err:
            if settings.offline_mode:
                raise RuntimeError(
                    f"Offline mode is enabled (OFFLINE_MODE=true) and embedding model '{model_name}' "
                    f"is not cached locally. Run `python scripts/download_models.py` first or set OFFLINE_MODE=false."
                ) from err
            raise
    return _model_instance


class EmbeddingEngine:
    """Generates L2-normalized dense embeddings for documents and queries."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.embedding_model_name

    def get_dimension(self) -> int:
        """Reads the embedding dimension dynamically from the loaded SentenceTransformer model."""
        model = get_embedding_model()
        dim = model.get_sentence_embedding_dimension()
        return int(dim) if dim else 384

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embeds a list of texts into L2-normalized float32 numpy vectors.
        Shape: (len(texts), embedding_dim)
        """
        if not texts:
            return np.empty((0, self.get_dimension()), dtype=np.float32)

        model = get_embedding_model()
        # normalize_embeddings=True ensures inner product equals cosine similarity
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embeds a single query string into an L2-normalized float32 vector.
        Prepends the BGE retrieval instruction prefix if enabled in settings.
        Shape: (1, embedding_dim)
        """
        model = get_embedding_model()
        query_text = query
        if settings.use_bge_query_prefix and "bge" in self.model_name.lower():
            prefix = settings.bge_query_prefix
            if not query.startswith(prefix):
                query_text = f"{prefix}{query}"
        emb = model.encode(
            [query_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return emb.astype(np.float32)
