"""
Pre-downloads all NLP models required for offline or first-run execution of ResearchLens AI:
- SentenceTransformer embedding model (settings.embedding_model_name)
- Cross-Encoder reranker model (settings.reranker_model_name)
- spaCy pipeline (en_core_web_sm)
- Optional local NLI verifier model (--with-nli: settings.nli_model_name)

Prints total cached disk usage after download.
"""

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure downloads are allowed even if user later enables OFFLINE_MODE
os.environ.pop("HF_HUB_OFFLINE", None)

from core.config import settings  # noqa: E402


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total / (1024 * 1024)


def download_all(with_nli: bool = False) -> None:
    """Downloads embedding, reranker, spaCy, and optionally NLI models."""
    import spacy
    from sentence_transformers import CrossEncoder, SentenceTransformer

    print(f"[1/3] Downloading embedding model: {settings.embedding_model_name} ...")
    emb = SentenceTransformer(settings.embedding_model_name, device=settings.embedding_device)
    print(f"  -> Loaded (dim={emb.get_sentence_embedding_dimension()})")

    print(f"[2/3] Downloading cross-encoder reranker: {settings.reranker_model_name} ...")
    CrossEncoder(settings.reranker_model_name)
    print("  -> Loaded")

    print("[3/3] Checking spaCy model: en_core_web_sm ...")
    if not spacy.util.is_package("en_core_web_sm"):
        from spacy.cli import download as spacy_download
        spacy_download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")
    print(f"  -> Loaded (core_web_sm {nlp.meta.get('version', 'unknown')})")

    if with_nli:
        print(f"[Optional] Downloading NLI entailment model: {settings.nli_model_name} ...")
        CrossEncoder(settings.nli_model_name)
        print("  -> Loaded")

    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    print(f"\nHuggingFace cache path: {hf_cache}")
    print(f"Approximate HF cache disk usage: {_dir_size_mb(hf_cache):.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-download ResearchLens AI models.")
    parser.add_argument(
        "--with-nli",
        action="store_true",
        help="Also download optional local NLI model (cross-encoder/nli-deberta-v3-small).",
    )
    args = parser.parse_args()
    download_all(with_nli=args.with_nli)
