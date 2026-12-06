"""Official Google Gen AI SDK (google-genai) client wrapper with retries,
automatic fallback model, streaming, batched embeddings, and Vision OCR."""

from __future__ import annotations

import logging
import time
from typing import Iterator

import numpy as np
from google import genai
from google.genai import types

from .config import DEFAULT_CHAT_MODELS, DEFAULT_EMBED_MODELS, Settings, get_settings

logger = logging.getLogger("researchmind.gemini")


class GeminiError(RuntimeError):
    """Raised when a Gemini API call fails or is misconfigured."""


def _is_retryable(e: Exception) -> bool:
    s = str(e)
    return any(x in s for x in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500", "INTERNAL", "timed out"))


def _is_model_missing(e: Exception) -> bool:
    s = str(e).lower()
    return "404" in s or "not_found" in s or "not found" in s or "not supported" in s


class Gemini:
    """Thin resilient wrapper over `google.genai.Client`."""

    def __init__(self, cfg: Settings | None = None):
        self.s = cfg or get_settings()
        self.last_model = self.s.chat_model
        if not self.s.google_api_key:
            raise GeminiError("Google API key is missing. Add it on the Settings page or in the .env file.")
        self.client = genai.Client(
            api_key=self.s.google_api_key,
            http_options=types.HttpOptions(
                timeout=15000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def list_models(self) -> tuple[list[str], list[str]]:
        """Return (chat_models, embedding_models) available for this API key."""
        chat, emb = [], []
        try:
            for m in self.client.models.list():
                name = (m.name or "").replace("models/", "")
                actions = getattr(m, "supported_actions", None) or []
                if "embedContent" in actions or "embedding" in name:
                    emb.append(name)
                elif "generateContent" in actions and "gemini" in name and not any(
                    x in name for x in ("tts", "image", "audio", "live", "transcribe")
                ):
                    chat.append(name)
        except Exception:
            return DEFAULT_CHAT_MODELS, DEFAULT_EMBED_MODELS
        return (
            sorted(set(chat), reverse=True) or DEFAULT_CHAT_MODELS,
            sorted(set(emb)) or DEFAULT_EMBED_MODELS,
        )

    def test_connection(self) -> str:
        """Perform a minimal live API call to verify connectivity."""
        return self.generate("Reply with exactly: OK", max_tokens=20, temperature=0.0).strip()

    def _config(
        self,
        system: str | None,
        max_tokens: int | None,
        json_mode: bool = False,
        temperature: float | None = None,
    ):
        kw = dict(
            temperature=self.s.temperature if temperature is None else temperature,
            max_output_tokens=max_tokens or self.s.max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        if system:
            kw["system_instruction"] = system
        if json_mode:
            kw["response_mime_type"] = "application/json"
        return types.GenerateContentConfig(**kw)

    def _models(self) -> list[str]:
        out = [self.s.chat_model]
        if self.s.fallback_model and self.s.fallback_model != self.s.chat_model:
            out.append(self.s.fallback_model)
        for m in DEFAULT_CHAT_MODELS:
            if m not in out:
                out.append(m)
        return out[:3]

    def generate(
        self,
        prompt: str | list,
        system: str | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
    ) -> str:
        """Generate text synchronously with retries and model fallback."""
        last: Exception | None = None
        for model in self._models():
            for attempt in range(2):
                try:
                    r = self.client.models.generate_content(
                        model=model,
                        contents=prompt,
                        config=self._config(system, max_tokens, json_mode, temperature),
                    )
                    self.last_model = model
                    return r.text or ""
                except Exception as e:  # noqa: BLE001
                    last = e
                    if _is_model_missing(e):
                        break
                    if _is_retryable(e) and attempt < 1:
                        time.sleep(1.5)
                        continue
                    break
        raise GeminiError(f"Gemini request failed: {last}")

    def stream(
        self,
        prompt: str | list,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream response tokens with automatic fallback before first emitted token."""
        last: Exception | None = None
        for model in self._models():
            emitted = False
            try:
                for chunk in self.client.models.generate_content_stream(
                    model=model,
                    contents=prompt,
                    config=self._config(system, max_tokens),
                ):
                    t = chunk.text
                    if t:
                        emitted = True
                        yield t
                self.last_model = model
                return
            except Exception as e:  # noqa: BLE001
                last = e
                if emitted:
                    yield f"\n\n_[stream interrupted: {e}]_"
                    return
                continue
        raise GeminiError(f"Gemini streaming failed: {last}")

    def embed(
        self,
        texts: list[str],
        task: str = "RETRIEVAL_DOCUMENT",
        progress_cb=None,
    ) -> list[list[float]]:
        """Batch-embed texts into normalized float vectors."""
        if not texts:
            return []
        out: list[list[float]] = []
        batch = 50
        for i in range(0, len(texts), batch):
            part = [t[:8000] if t.strip() else " " for t in texts[i : i + batch]]
            for attempt in range(2):
                try:
                    r = self.client.models.embed_content(
                        model=self.s.embed_model,
                        contents=part,
                        config=types.EmbedContentConfig(
                            task_type=task,
                            output_dimensionality=self.s.embed_dim,
                        ),
                    )
                    for e in r.embeddings:
                        v = np.asarray(e.values, dtype=np.float32)
                        n = float(np.linalg.norm(v))
                        out.append((v / n if n else v).tolist())
                    break
                except Exception as e:  # noqa: BLE001
                    if _is_retryable(e) and attempt < 1:
                        time.sleep(1.5)
                        continue
                    raise GeminiError(f"Embedding failed: {e}") from e
            if progress_cb:
                progress_cb(min(i + batch, len(texts)), len(texts))
        return out

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a single search query into a normalized float32 numpy vector (fail-fast)."""
        r = self.client.models.embed_content(
            model=self.s.embed_model,
            contents=[text[:8000] if text.strip() else " "],
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=self.s.embed_dim,
            ),
        )
        v = np.asarray(r.embeddings[0].values, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def ocr_image(self, image_bytes: bytes, mime: str = "image/png") -> str:
        """Use Gemini Vision to transcribe a scanned document page."""
        part = types.Part.from_bytes(data=image_bytes, mime_type=mime)
        return self.generate(
            [part, "Transcribe all text on this page exactly, preserving paragraphs. Output only the text."],
            max_tokens=4096,
            temperature=0.0,
        )


def get_gemini_client(cfg: Settings | None = None) -> Gemini | None:
    """Return an initialized Gemini client or None if no API key is configured."""
    s = cfg or get_settings()
    if not s.google_api_key:
        return None
    try:
        return Gemini(s)
    except Exception as exc:
        logger.warning("Could not initialize Gemini client: %s", exc)
        return None


class LLMHealthClient:
    """Lightweight status adapter matching ResearchLens UI health_check contract."""

    def __init__(self, cfg: Settings | None = None):
        self.s = cfg or get_settings()

    def health_check(self, live: bool = False) -> dict[str, str]:
        if not self.s.google_api_key:
            return {
                "status": "unconfigured",
                "model": self.s.chat_model,
                "message": "Missing GOOGLE_API_KEY / GEMINI_API_KEY (offline heuristic mode active).",
            }
        if not live:
            return {
                "status": "healthy",
                "model": self.s.chat_model,
                "message": "Gemini API key configured.",
            }
        try:
            gem = Gemini(self.s)
            reply = gem.test_connection()
            return {
                "status": "healthy",
                "model": getattr(gem, "last_model", self.s.chat_model),
                "message": f"Connected (response: {reply})",
            }
        except Exception as exc:
            return {
                "status": "error",
                "model": self.s.chat_model,
                "message": str(exc)[:200],
            }


def get_llm_client(cfg: Settings | None = None) -> LLMHealthClient:
    """Return health-checkable client for Dashboard, Sidebar, and Settings."""
    return LLMHealthClient(cfg or get_settings())
