"""Bounded, fail-closed LLM client with OpenAI/Gemini support and deterministic fallback."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional, TypeVar

from pydantic import BaseModel

from signal_desk.config import DeskSettings
from signal_desk.ingestion.verifier import sanitize_external_text
from signal_desk.models import RunMode

T = TypeVar("T", bound=BaseModel)

DEFAULT_MAX_CALLS = 12
DEFAULT_MAX_INPUT_CHARS = 12_000


class DeskLLMClient:
    """Server-side env-key LLM wrapper enforcing offline mode, timeouts, and call caps."""

    def __init__(
        self,
        settings: DeskSettings,
        *,
        max_calls: Optional[int] = None,
        max_input_chars: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> None:
        self.settings = settings
        effective_calls = max_calls if max_calls is not None else settings.llm_max_calls
        effective_chars = max_input_chars if max_input_chars is not None else settings.llm_max_input_chars
        self.max_calls = max(1, effective_calls)
        self.max_input_chars = max(500, effective_chars)
        self.timeout_s = max(0.1, float(timeout_s if timeout_s is not None else settings.http_timeout_s))

        self._lock = threading.Lock()
        self._call_count = 0
        self._total_latency_ms = 0.0
        self._used_live_llm = False
        self._fallback_reasons: list[str] = []

    @property
    def is_live_enabled(self) -> bool:
        """Return True only when RunMode.LIVE is active and a server-side key exists."""
        return self.settings.mode == RunMode.LIVE and self.settings.has_llm_credentials

    @property
    def call_count(self) -> int:
        with self._lock:
            return self._call_count

    @property
    def total_latency_ms(self) -> float:
        with self._lock:
            return round(self._total_latency_ms, 2)

    @property
    def used_live_llm(self) -> bool:
        with self._lock:
            return self._used_live_llm

    @property
    def effective_provider(self) -> str:
        if self.used_live_llm:
            return self.settings.llm_provider.lower()
        return "local"

    @property
    def effective_model_name(self) -> str:
        if self.used_live_llm:
            return self.settings.llm_model
        if self.settings.mode == RunMode.REPLAY:
            return "replay-deterministic"
        return "deterministic-fallback"

    @property
    def fallback_reasons(self) -> list[str]:
        with self._lock:
            return list(self._fallback_reasons)

    def _record_fallback(self, reason: str) -> None:
        with self._lock:
            if reason not in self._fallback_reasons:
                self._fallback_reasons.append(reason)

    def _truncate_prompt(self, text: str) -> str:
        sanitized = sanitize_external_text(text)
        if len(sanitized) <= self.max_input_chars:
            return sanitized
        return sanitized[: self.max_input_chars - 24] + "\n[truncated-input-limit]"

    def _call_openai_compat(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        from openai import OpenAI

        provider = self.settings.llm_provider.lower()
        if provider == "gemini":
            api_key = self.settings.gemini_api_key
            base_url = self.settings.openai_base_url or "https://generativelanguage.googleapis.com/v1beta/openai/"
        else:
            api_key = self.settings.openai_api_key
            base_url = self.settings.openai_base_url

        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.timeout_s,
            "max_retries": 0,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        client = OpenAI(**client_kwargs)
        completion = client.beta.chat.completions.parse(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format=response_model,
            temperature=0.1,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raw_content = completion.choices[0].message.content or "{}"
            return response_model.model_validate_json(raw_content)
        return parsed

    def _call_google_genai(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        from google import genai  # type: ignore[import-not-found]
        from google.genai import types  # type: ignore[import-not-found]

        client = genai.Client(api_key=self.settings.gemini_api_key)
        response = client.models.generate_content(
            model=self.settings.llm_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=response_model,
                temperature=0.1,
            ),
        )
        return response_model.model_validate_json(response.text)

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        fallback_fn: Callable[[], T],
    ) -> tuple[T, bool]:
        """Generate a validated Pydantic output, falling back deterministically offline or on error."""
        if not self.is_live_enabled:
            if self.settings.mode != RunMode.LIVE:
                self._record_fallback(f"offline_mode:{self.settings.mode.value}")
            else:
                self._record_fallback("missing_server_api_key")
            return fallback_fn(), False

        with self._lock:
            if self._call_count >= self.max_calls:
                self._record_fallback(f"max_calls_reached:{self.max_calls}")
                return fallback_fn(), False
            self._call_count += 1

        bounded_user = self._truncate_prompt(user_prompt)
        started = time.perf_counter()
        try:
            provider = self.settings.llm_provider.lower()
            if provider == "gemini":
                try:
                    result = self._call_google_genai(system_prompt, bounded_user, response_model)
                except ImportError:
                    result = self._call_openai_compat(system_prompt, bounded_user, response_model)
            else:
                result = self._call_openai_compat(system_prompt, bounded_user, response_model)

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self._total_latency_ms += elapsed_ms
                self._used_live_llm = True
            return result, True
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            with self._lock:
                self._total_latency_ms += elapsed_ms
            self._record_fallback(f"live_call_failed:{type(exc).__name__}")
            return fallback_fn(), False
