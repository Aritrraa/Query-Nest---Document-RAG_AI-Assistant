"""Service layer for LLM orchestration and embeddings."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

logger = logging.getLogger(__name__)


class LLMServiceError(RuntimeError):
    """Base error for LLM interactions."""


class LLMUnavailableError(LLMServiceError):
    """Raised when API key is missing or provider cannot be reached."""


class LLMRateLimitError(LLMServiceError):
    """Raised when API quota or rate limit is exceeded."""


class LLMTimeoutError(LLMServiceError):
    """Raised when LLM call times out."""


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*?)\n```$", text, re.S | re.I)
    if m:
        return m.group(1).strip()
    # Fallback: extract outermost JSON object or array
    obj_start = text.find("{")
    arr_start = text.find("[")
    if obj_start == -1 and arr_start == -1:
        return text
    if arr_start != -1 and (obj_start == -1 or arr_start < obj_start):
        end = text.rfind("]")
        return text[arr_start : end + 1] if end != -1 else text
    end = text.rfind("}")
    return text[obj_start : end + 1] if end != -1 else text


class LLMService:
    """Google GenAI wrapper using the official google-genai SDK with strict error handling."""

    SUPPORTED_MODELS: tuple[str, ...] = (
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-flash-lite-latest",
    )

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-3.5-flash-lite",
        timeout_seconds: int = 45,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self.last_used_model = model_name
        self.timeout_seconds = timeout_seconds
        self._client: genai.Client | None = None
        self._fallback_models = list(self.SUPPORTED_MODELS)

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _get_client(self) -> genai.Client:
        if not self.api_key:
            raise LLMUnavailableError(
                "GEMINI_API_KEY is not configured. Add a valid key to .env.local to run AI reasoning."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=genai_types.HttpOptions(
                    timeout=self.timeout_seconds * 1000
                ),
            )
        return self._client

    def get_llamaindex_llm(self) -> Any:
        """Return a LlamaIndex GoogleGenAI LLM instance when needed."""
        if not self.api_key:
            raise LLMUnavailableError("GEMINI_API_KEY is not configured.")
        from llama_index.llms.google_genai import GoogleGenAI

        return GoogleGenAI(model=self.model_name, api_key=self.api_key)

    def _call_model(
        self,
        prompt: str,
        config: genai_types.GenerateContentConfig,
        preferred_models: list[str] | None = None,
    ) -> str:
        """Invoke Gemini with automatic model fallback on 404/503 and normalized error handling."""
        client = self._get_client()
        base_list = preferred_models or [self.model_name]
        candidates = list(base_list) + [
            m for m in self._fallback_models if m not in base_list
        ]
        last_api_error: Exception | None = None

        for idx, candidate in enumerate(candidates):
            try:
                response = client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise LLMServiceError("Gemini returned an empty response.")
                self.last_used_model = candidate
                if candidate != self.model_name:
                    logger.info(
                        "Request served via fallback Gemini model '%s' (configured: '%s')",
                        candidate,
                        self.model_name,
                    )
                return text
            except genai_errors.APIError as exc:
                msg = str(exc)
                code = getattr(exc, "code", None)
                if code in (404, 503, 504) and idx + 1 < len(candidates):
                    logger.warning("Model '%s' returned %s, trying fallback...", candidate, code)
                    last_api_error = exc
                    time.sleep(1.0)
                    continue
                if code == 504:
                    raise LLMTimeoutError(
                        f"Gemini upstream request timed out ({code}). Please retry."
                    ) from exc
                if code == 429 or "quota" in msg.lower() or "rate" in msg.lower():
                    raise LLMRateLimitError(
                        "Gemini API rate limit or quota reached. Please wait a moment and retry."
                    ) from exc
                if code in (401, 403):
                    raise LLMUnavailableError(
                        f"Gemini API authentication failed ({code}). Check GEMINI_API_KEY in .env.local."
                    ) from exc
                raise LLMServiceError(f"Gemini API error: {msg}") from exc
            except TimeoutError as exc:
                raise LLMTimeoutError(
                    f"Gemini request timed out after {self.timeout_seconds}s."
                ) from exc
            except Exception as exc:
                if "timed out" in str(exc).lower() or "timeout" in str(exc).lower():
                    raise LLMTimeoutError(
                        f"Gemini request timed out after {self.timeout_seconds}s."
                    ) from exc
                raise LLMServiceError(f"LLM generation failed: {exc}") from exc

        raise LLMServiceError(f"All Gemini candidate models failed: {last_api_error}")

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
    ) -> str:
        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            system_instruction=system_instruction,
        )
        return self._call_model(prompt, config)

    def generate_json(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float = 0.1,
        max_output_tokens: int = 4096,
    ) -> Any:
        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            system_instruction=system_instruction,
        )
        raw = self._call_model(prompt, config)
        cleaned = _strip_json_fences(raw)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as first_exc:
            # Attempt tolerant parse with dirtyjson if installed
            try:
                import dirtyjson

                return json.loads(json.dumps(dirtyjson.loads(cleaned)))
            except Exception:
                pass
            # Retry once with stronger model for complex structured JSON
            logger.warning("Primary JSON parse failed (%s); retrying with gemini-3.5-flash", first_exc)
            retry_raw = self._call_model(
                prompt,
                config,
                preferred_models=["gemini-3.5-flash", "gemini-3.5-flash-lite"],
            )
            retry_cleaned = _strip_json_fences(retry_raw)
            try:
                return json.loads(retry_cleaned)
            except json.JSONDecodeError as exc:
                try:
                    import dirtyjson

                    return json.loads(json.dumps(dirtyjson.loads(retry_cleaned)))
                except Exception:
                    raise LLMServiceError(
                        f"Failed to parse structured JSON from LLM: {exc}"
                    ) from exc


class EmbeddingService:
    """Provides local SentenceTransformer embeddings (fast/offline) or Gemini embeddings."""

    def __init__(
        self,
        provider: str = "local",
        local_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        gemini_api_key: str = "",
        gemini_model: str = "gemini-embedding-001",
    ) -> None:
        self.provider = provider
        self.local_model = local_model
        self.gemini_api_key = gemini_api_key
        self.gemini_model = gemini_model
        self._st_model: Any = None
        self._genai_client: genai.Client | None = None

    def _get_local_model(self) -> Any:
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            try:
                self._st_model = SentenceTransformer(
                    self.local_model, local_files_only=True
                )
            except Exception:
                self._st_model = SentenceTransformer(self.local_model)
        return self._st_model

    def _get_genai_client(self) -> genai.Client:
        if not self.gemini_api_key:
            raise LLMUnavailableError("GEMINI_API_KEY missing for Gemini embeddings.")
        if self._genai_client is None:
            self._genai_client = genai.Client(api_key=self.gemini_api_key)
        return self._genai_client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.provider == "gemini" and self.gemini_api_key:
            client = self._get_genai_client()
            vectors: list[list[float]] = []
            # Batch in groups of 50 to respect payload limits
            for i in range(0, len(texts), 50):
                batch = texts[i : i + 50]
                res = client.models.embed_content(
                    model=self.gemini_model,
                    contents=batch,
                )
                for emb in res.embeddings:
                    vectors.append(list(emb.values))
            return vectors

        model = self._get_local_model()
        arr = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [row.tolist() for row in arr]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
