"""Central configuration backed by .env and data/settings.json."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

DATA_DIR = Path(os.getenv("RESEARCHMIND_DATA_DIR", ROOT_DIR / "data"))
PAPERS_DIR = DATA_DIR / "papers"
DB_PATH = DATA_DIR / "researchmind.db"
SETTINGS_PATH = DATA_DIR / "settings.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
PAPERS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CHAT_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-pro-preview",
]
DEFAULT_EMBED_MODELS = ["gemini-embedding-001", "gemini-embedding-2-preview"]


@dataclass
class Settings:
    """Application runtime configuration."""

    google_api_key: str = field(
        default_factory=lambda: os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    )
    chat_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_CHAT_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    )
    fallback_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    )
    embed_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
    )
    embed_dim: int = int(os.getenv("GEMINI_EMBED_DIM", "768"))
    temperature: float = float(os.getenv("GEMINI_TEMPERATURE", "0.3"))
    max_output_tokens: int = int(os.getenv("GEMINI_MAX_TOKENS", "4096"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE_TOKENS", "500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "80"))
    top_k: int = int(os.getenv("DEFAULT_TOP_K", "6"))
    output_language: str = os.getenv("OUTPUT_LANGUAGE", "English")

    # ---- Compatibility properties for ResearchLens UI ----
    @property
    def database_path(self) -> str:
        return str(DB_PATH)

    @property
    def upload_dir(self) -> str:
        return str(PAPERS_DIR)

    @property
    def llm_provider(self) -> str:
        return "gemini"

    @property
    def gemini_model(self) -> str:
        return self.chat_model

    @property
    def gemini_api_key(self) -> str:
        return self.google_api_key

    @property
    def embedding_model_name(self) -> str:
        return self.embed_model

    @property
    def embedding_device(self) -> str:
        return "cloud (gemini-api)"

    @property
    def reranker_model_name(self) -> str:
        return "lexical-proximity + rrf"

    @property
    def enable_reranker(self) -> bool:
        return True

    @property
    def chunk_size_tokens(self) -> int:
        return self.chunk_size

    @property
    def chunk_overlap_tokens(self) -> int:
        return self.chunk_overlap

    @property
    def ollama_base_url(self) -> str:
        return ""

    @property
    def ollama_model(self) -> str:
        return ""

    @property
    def openai_model(self) -> str:
        return ""

    def save(self) -> None:
        """Persist settings overrides to data/settings.json."""
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls) -> "Settings":
        """Load settings from environment variables overridden by data/settings.json."""
        load_dotenv(ROOT_DIR / ".env", override=False)
        s = cls()
        if SETTINGS_PATH.exists():
            try:
                saved = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
                for k, v in saved.items():
                    if hasattr(s, k) and v not in (None, ""):
                        setattr(s, k, v)
            except Exception:
                pass
        if not s.google_api_key:
            s.google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
        return s


def get_settings() -> Settings:
    """Always load freshest settings (environment + saved JSON)."""
    return Settings.load()


settings = Settings.load()
