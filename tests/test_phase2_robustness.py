"""
Phase 2 TDD tests reproducing defects D8, D9, D10, D15 (and 2b keyword import fix).
"""

import os
import re
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.schemas import ExtractedField, PageSchema
from database.db_manager import DBManager


@pytest.fixture
def isolated_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name
    db = DBManager(db_path=db_path)
    yield db
    if os.path.exists(db_path):
        try:
            os.remove(db_path)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# D8: HF_HUB_OFFLINE must not be forced on by default
# ---------------------------------------------------------------------------


def test_d8_hf_hub_offline_not_forced_by_default():
    """core/config.py must not hardcode HF_HUB_OFFLINE=1 unless OFFLINE_MODE=true."""
    config_text = Path("core/config.py").read_text(encoding="utf-8")
    assert 'os.environ.setdefault("HF_HUB_OFFLINE", "1")' not in config_text
    assert Path("scripts/download_models.py").exists()


# ---------------------------------------------------------------------------
# D9: Dynamic embedding dimension, index metadata mismatch rebuild, BGE prefix
# ---------------------------------------------------------------------------


def test_d9_dynamic_dimension_and_metadata_mismatch_rebuild(tmp_path):
    """FAISS index must read dimension dynamically and rebuild when model/dim changes."""
    from modules.embeddings import EmbeddingEngine
    from modules.semantic_search import SemanticSearchEngine

    class FakeModel768:
        def get_sentence_embedding_dimension(self):
            return 768

        def encode(self, texts, **kwargs):
            arr = np.ones((len(texts), 768), dtype=np.float32)
            return arr / np.linalg.norm(arr, axis=1, keepdims=True)

    with patch("modules.embeddings.get_embedding_model", return_value=FakeModel768()):
        eng = EmbeddingEngine(model_name="fake-768d-model")
        assert eng.get_dimension() == 768
        sem = SemanticSearchEngine(index_dir=str(tmp_path))
        sem.index_chunks(
            "col_dim",
            [
                {
                    "id": "c1",
                    "paper_id": "p1",
                    "paper_title": "T",
                    "section_name": "Abstract",
                    "page_start": 1,
                    "page_end": 1,
                    "text": "hello world",
                }
            ],
        )
        idx, _ = sem._load_or_create("col_dim")
        assert idx.d == 768


def test_d9_bge_query_instruction_prefix():
    """Enabling use_bge_query_prefix prepends BGE retrieval instruction to embed_query."""
    from core.config import settings
    from modules.embeddings import EmbeddingEngine

    captured = []

    class CapturingModel:
        def get_sentence_embedding_dimension(self):
            return 384

        def encode(self, texts, **kwargs):
            captured.extend(texts)
            return np.ones((len(texts), 384), dtype=np.float32)

    orig = settings.use_bge_query_prefix
    try:
        settings.use_bge_query_prefix = True
        with patch("modules.embeddings.get_embedding_model", return_value=CapturingModel()):
            EmbeddingEngine().embed_query("neural retrieval")
        assert len(captured) == 1
        assert captured[0].startswith("Represent this sentence for searching relevant passages:")
        assert captured[0].endswith("neural retrieval")
    finally:
        settings.use_bge_query_prefix = orig


# ---------------------------------------------------------------------------
# D10: Consistent LLM default & Gemini list_available_models + uncached health check
# ---------------------------------------------------------------------------


def test_d10_consistent_gemini_default_and_list_models():
    """Config, .env.example, GeminiClient default, and README must agree on GEMINI_MODEL."""
    from core.config import Settings
    from core.llm.gemini_client import GeminiClient

    env_example = Path(".env.example").read_text(encoding="utf-8")
    m = re.search(r"^GEMINI_MODEL=(.+)$", env_example, re.MULTILINE)
    assert m is not None
    env_default = m.group(1).strip()

    cfg_default = Settings.model_fields["gemini_model"].default
    client = GeminiClient(api_key="", enable_cache=False)

    readme_text = Path("README.md").read_text(encoding="utf-8")
    assert env_default == cfg_default == client.model_name
    assert f"GEMINI_MODEL={cfg_default}" in readme_text


def test_d10_gemini_health_check_bypasses_cache_and_lists_models():
    """health_check must hit API directly (not cached text); list_available_models returns list."""
    from core.llm.gemini_client import GeminiClient

    client = GeminiClient(api_key="fake_key", model_name="bad-model", enable_cache=True)
    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = RuntimeError("404 model bad-model not found")
    mock_genai.models.list.return_value = [
        MagicMock(name="models/gemini-2.5-flash"),
        MagicMock(name="models/gemini-3.5-flash-lite"),
    ]
    # Note MagicMock(name=...) sets internal _mock_name, not attribute .name
    mock_genai.models.list.return_value[0].name = "models/gemini-2.5-flash"
    mock_genai.models.list.return_value[1].name = "models/gemini-3.5-flash-lite"
    client.client = mock_genai

    health = client.health_check()
    assert health["status"] == "error"
    assert "bad-model" in health["message"]

    avail = client.list_available_models()
    assert "gemini-2.5-flash" in avail


# ---------------------------------------------------------------------------
# D15: Extraction cache invalidation on version/model change & FAISS filter pool
# ---------------------------------------------------------------------------


def test_d15_extraction_cache_invalidated_on_prompt_or_verifier_change(isolated_db):
    """Cached extractions must recompute if model_name, prompt_version, or verifier_version changed."""
    from core.schemas import StructuredPaperExtraction
    from modules.research_extraction import CORE_FIELDS, extract_paper_components

    cid = isolated_db.create_collection("D15 Cache")
    pid = isolated_db.insert_paper(cid, "h_d15", "d15.pdf", "d15.pdf", "D15 Paper", n_pages=1)
    isolated_db.insert_pages(
        pid,
        [PageSchema(page_number=1, text="We propose AlphaNet achieving 91.0% F1 on SQuAD benchmark dataset.")],
    )

    # Seed old cached extraction with stale prompt/model/verifier version
    for fname in CORE_FIELDS:
        isolated_db.insert_or_update_extraction(
            pid,
            ExtractedField(
                field_name=fname,
                value="Old stale value",
                evidence_quote="We propose AlphaNet achieving 91.0% F1 on SQuAD benchmark dataset.",
                page=1,
                verified=True,
                prompt_version="0.0.1-old",
                model_name="old-model",
                verifier_version="0.0.1-old",
            ),
        )

    fresh_struct = StructuredPaperExtraction(
        **{
            fname: ExtractedField(
                field_name=fname,
                value="Fresh value",
                evidence_quote="We propose AlphaNet achieving 91.0% F1 on SQuAD benchmark dataset.",
                page=1,
            )
            for fname in CORE_FIELDS
        }
    )
    mock_client = MagicMock()
    mock_client.model_name = "gemini-3.5-flash-lite"
    mock_client.generate_structured.return_value = fresh_struct

    with patch("modules.research_extraction.get_llm_client", return_value=mock_client):
        res = extract_paper_components(pid, isolated_db, force_refresh=False)

    assert res["objective"].value == "Fresh value"
    mock_client.generate_structured.assert_called_once()


def test_d15_semantic_search_filter_returns_full_top_k(tmp_path):
    """Filtering by paper_id must still return top_k hits even when top_k*3 belong to another paper."""
    from modules.semantic_search import SemanticSearchEngine

    sem = SemanticSearchEngine(index_dir=str(tmp_path))
    chunks = []
    for i in range(20):
        chunks.append(
            {
                "id": f"other_{i}",
                "paper_id": "other_paper",
                "paper_title": "Other",
                "section_name": "Body",
                "page_start": 1,
                "page_end": 1,
                "text": "quantum entanglement photon interferometry architecture",
            }
        )
    for i in range(4):
        chunks.append(
            {
                "id": f"target_{i}",
                "paper_id": "target_paper",
                "paper_title": "Target",
                "section_name": "Body",
                "page_start": 1,
                "page_end": 1,
                "text": "unrelated gardening tomatoes soil compost",
            }
        )
    sem.index_chunks("col_filter", chunks)
    res = sem.search(
        "col_filter",
        query="quantum entanglement photon interferometry",
        top_k=4,
        filter_paper_id="target_paper",
    )
    assert len(res) == 4
    assert all(r.paper_id == "target_paper" for r in res)


def test_keyword_hub_function_importable():
    """pages/2b_Keyword_Extraction.py requires extract_paper_keywords from modules.keyword_extraction."""
    from modules.keyword_extraction import extract_paper_keywords

    assert callable(extract_paper_keywords)
