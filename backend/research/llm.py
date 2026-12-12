"""Unified, provider-agnostic LLM adapter.

Phase 1 needs a model interface, prompt-version tracking and token/latency
records.  The adapter is intentionally small: an OpenAI-compatible endpoint
covers vLLM, Ollama's OpenAI-compatible API, and hosted providers; a mock
adapter is used only in unit tests.

Responses are parsed with ``json.loads``.  No ``eval`` is used anywhere in the
research engine.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from .logging_config import llm_io_logging_enabled
from .models import LLMJSONResult, LLMResponse

logger = logging.getLogger("research.llm")


def _logged_body(text: str) -> str:
    """Return the full body when prompt logging is enabled, else a marker."""

    if llm_io_logging_enabled():
        return text if text else "<empty>"
    return "<body hidden: set RESEARCH_LOG_LLM_IO=1 to log full prompt/response>"



class LLMError(RuntimeError):
    """Base error for model configuration, transport and response failures."""

    def __init__(self, message: str, calls: Optional[List[LLMResponse]] = None):
        super().__init__(message)
        self.calls = list(calls or [])


class LLMConfigurationError(LLMError):
    """The requested model profile is not configured."""


class LLMResponseError(LLMError):
    """The model did not return a valid JSON object after the retry."""


def extract_json_object(text: str) -> Dict[str, Any]:
    """Extract one JSON object from model text without evaluating code."""

    if not text or not text.strip():
        raise ValueError("empty model response")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < 0 or end < start:
        raise ValueError("no JSON object found in model response")
    try:
        data = json.loads(stripped[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON object: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError("model response is not a JSON object")
    return data


class LLMAdapter(ABC):
    """Minimal async adapter with structured-response validation."""

    model_id: str
    provider: str = "unknown"

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        prompt_version: str = "unknown",
    ) -> LLMResponse:
        raise NotImplementedError

    async def generate_json(
        self,
        prompt: str,
        required_keys: Sequence[str],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        prompt_version: str = "unknown",
    ) -> LLMJSONResult:
        """Request a JSON object and retry once on invalid structured output.

        Both attempts are returned in ``LLMJSONResult.calls`` so the decision
        trace records the true number of model calls.  On failure the exception
        carries whatever calls completed.
        """

        required = list(required_keys)
        calls: List[LLMResponse] = []
        last_error: Optional[Exception] = None
        for attempt in range(2):
            current_prompt = prompt
            if attempt == 1:
                current_prompt = (
                    prompt
                    + "\n\nYour previous response was not a valid JSON object. "
                    + "Return ONLY one JSON object with these keys: "
                    + ", ".join(required)
                    + ". No markdown fences, no explanation."
                )
            try:
                response = await self.generate(
                    current_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    prompt_version=prompt_version,
                )
                calls.append(response)
                data = extract_json_object(response.text)
                missing = [key for key in required if key not in data]
                if missing:
                    raise ValueError(f"missing required keys: {missing}")
                return LLMJSONResult(data=data, calls=calls)
            except LLMError as exc:
                # Transport/model errors are not helped by a format retry.
                exc.calls = calls + list(exc.calls)
                raise
            except Exception as exc:  # invalid JSON, missing keys
                last_error = exc
                logger.warning(
                    "LLM structured response invalid (attempt %d/2): %s",
                    attempt + 1,
                    exc,
                )
        raise LLMResponseError(
            f"model did not return a valid JSON object: {last_error}", calls=calls
        )


class OpenAICompatibleAdapter(LLMAdapter):
    """Adapter for any OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        provider: str = "openai_compatible",
        timeout: float = 60.0,
        json_mode: bool = False,
        extra_body: Optional[Dict[str, Any]] = None,
    ):
        if not model_id:
            raise LLMConfigurationError("model_id is required")
        self.model_id = model_id
        self.base_url = base_url or None
        self.api_key = api_key or "EMPTY"
        self.provider = provider
        self.timeout = timeout
        self.json_mode = json_mode
        self.extra_body = dict(extra_body or {})
        self._client = None

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        prompt_version: str = "unknown",
    ) -> LLMResponse:
        start = time.perf_counter()
        request: Dict[str, Any] = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.json_mode:
            request["response_format"] = {"type": "json_object"}
        if self.extra_body:
            request["extra_body"] = dict(self.extra_body)
        logger.info(
            "LLM INPUT | model=%s provider=%s prompt_version=%s json_mode=%s\n"
            "----- input prompt -----\n%s\n----- end input prompt -----",
            self.model_id,
            self.provider,
            prompt_version,
            self.json_mode,
            _logged_body(prompt),
        )
        try:
            response = await self._get_client().chat.completions.create(**request)
        except Exception as exc:
            logger.error(
                "LLM INPUT FAILED | model=%s provider=%s prompt_version=%s "
                "error=%s: %s\n----- input prompt -----\n%s\n"
                "----- end input prompt -----",
                self.model_id,
                self.provider,
                prompt_version,
                type(exc).__name__,
                exc,
                _logged_body(prompt),
            )
            raise LLMError(
                f"{self.provider} request failed: {type(exc).__name__}: {exc}"
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000.0
        content = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        output_tokens = getattr(usage, "completion_tokens", None) if usage else None
        logger.info(
            "LLM OUTPUT | model=%s provider=%s prompt_version=%s latency_ms=%.1f "
            "input_tokens=%s output_tokens=%s\n"
            "----- output response -----\n%s\n----- end output response -----",
            self.model_id,
            self.provider,
            prompt_version,
            latency_ms,
            input_tokens,
            output_tokens,
            _logged_body(content),
        )
        return LLMResponse(
            text=content,
            prompt_text=prompt,
            model_id=self.model_id,
            prompt_version=prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=round(latency_ms, 3),
        )


class MockLLMAdapter(LLMAdapter):
    """Deterministic adapter used only by unit tests.

    Mock responses are never empirical outcomes and must not be used to produce
    paper results.  Token counts are left unavailable (``None``) instead of
    inventing measurements.
    """

    def __init__(
        self,
        responses: Union[Sequence[Union[str, Dict[str, Any], Exception]], Callable[[str], Union[str, Dict[str, Any], Exception]]],
        *,
        model_id: str = "mock-model",
    ):
        self._responses = responses
        if isinstance(responses, (list, tuple)):
            self._queue = list(responses)
        else:
            self._queue = None
        self.model_id = model_id
        self.provider = "mock"
        self.prompts: List[str] = []

    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        prompt_version: str = "unknown",
    ) -> LLMResponse:
        self.prompts.append(prompt)
        if self._queue is None:
            item = self._responses(prompt)  # type: ignore[operator]
        else:
            if not self._queue:
                raise LLMError("mock adapter has no remaining responses")
            item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            text = json.dumps(item)
        else:
            text = str(item)
        return LLMResponse(
            text=text,
            prompt_text=prompt,
            model_id=self.model_id,
            prompt_version=prompt_version,
            input_tokens=None,
            output_tokens=None,
            latency_ms=0.0,
        )


class CachedLLMAdapter(LLMAdapter):
    """Optional in-memory deterministic response cache."""

    def __init__(self, inner: LLMAdapter):
        self.inner = inner
        self.model_id = inner.model_id
        self.provider = f"{inner.provider}+cache"
        self._cache: Dict[str, LLMResponse] = {}

    @staticmethod
    def _key(model_id: str, prompt: str, prompt_version: str) -> str:
        payload = "\x00".join((model_id, prompt_version, prompt))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    async def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        prompt_version: str = "unknown",
    ) -> LLMResponse:
        key = self._key(self.model_id, prompt, prompt_version)
        cached = self._cache.get(key)
        if cached is not None:
            logger.info(
                "LLM CACHE HIT (no model call) | model=%s prompt_version=%s\n"
                "----- input prompt -----\n%s\n"
                "----- cached output response -----\n%s\n"
                "----- end cached output response -----",
                self.model_id,
                prompt_version,
                _logged_body(prompt),
                _logged_body(cached.text),
            )
            return cached.model_copy(
                update={"cached": True, "latency_ms": 0.0}
            )
        response = await self.inner.generate(
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            prompt_version=prompt_version,
        )
        self._cache[key] = response
        return response


def resolve_adapter_from_env(profile: Optional[str] = None) -> LLMAdapter:
    """Build a configured adapter for a named profile.

    Recognised profiles:

    * ``local_small`` -- ``LOCAL_LLM_BASE_URL`` + ``LOCAL_SMALL_MODEL``
    * ``strong`` -- ``STRONG_LLM_BASE_URL`` + ``STRONG_MODEL`` +
      ``STRONG_LLM_API_KEY``

    The strong profile never falls back to an unrelated API key; if it is not
    explicitly configured, selection fails instead of silently calling another
    provider.
    """

    name = (profile or os.getenv("RESEARCH_DEFAULT_MODEL_PROFILE") or "local_small").strip()
    json_mode_env = os.getenv("LLM_JSON_MODE")
    if json_mode_env is None:
        # Local OpenAI-compatible servers such as Ollama benefit from JSON mode.
        json_mode = name == "local_small"
    else:
        json_mode = json_mode_env.strip().lower() in {"1", "true", "yes", "on"}
    if name == "local_small":
        base_url = os.getenv("LOCAL_LLM_BASE_URL")
        model_id = os.getenv("LOCAL_SMALL_MODEL")
        api_key = os.getenv("LOCAL_LLM_API_KEY") or "EMPTY"
        if not base_url or not model_id:
            raise LLMConfigurationError(
                "local_small model is not configured; set LOCAL_LLM_BASE_URL "
                "and LOCAL_SMALL_MODEL"
            )
        adapter: LLMAdapter = OpenAICompatibleAdapter(
            model_id=model_id,
            base_url=base_url,
            api_key=api_key,
            provider="local_small",
            json_mode=json_mode,
        )
    elif name == "strong":
        model_id = os.getenv("STRONG_MODEL")
        api_key = os.getenv("STRONG_LLM_API_KEY") or os.getenv("STRONG_API_KEY")
        base_url = os.getenv("STRONG_LLM_BASE_URL") or os.getenv("STRONG_BASE_URL")
        if not model_id or not api_key:
            raise LLMConfigurationError(
                "strong model is not configured; set STRONG_MODEL, "
                "STRONG_LLM_API_KEY and optionally STRONG_LLM_BASE_URL"
            )
        is_deepseek = "deepseek" in (base_url or "").lower() or "deepseek" in model_id.lower()
        # DeepSeek reasoning models return their chain of thought separately
        # and can leave message.content empty when max_tokens is consumed by
        # reasoning. Disable thinking unless the operator overrides it.
        extra_body: Optional[Dict[str, Any]] = None
        extra_body_env = os.getenv("STRONG_LLM_EXTRA_BODY")
        if extra_body_env and extra_body_env.strip():
            try:
                parsed = json.loads(extra_body_env)
            except json.JSONDecodeError as exc:
                raise LLMConfigurationError(
                    f"STRONG_LLM_EXTRA_BODY is not valid JSON: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise LLMConfigurationError(
                    "STRONG_LLM_EXTRA_BODY must be a JSON object"
                )
            extra_body = parsed
        elif is_deepseek:
            extra_body = {"thinking": {"type": "disabled"}}
        # DeepSeek supports JSON mode; use it unless LLM_JSON_MODE was set
        # explicitly to a false value.
        if is_deepseek and json_mode_env is None:
            json_mode = True
        adapter = OpenAICompatibleAdapter(
            model_id=model_id,
            base_url=base_url,
            api_key=api_key,
            provider="strong",
            json_mode=json_mode,
            extra_body=extra_body,
        )
    else:
        raise LLMConfigurationError(f"unknown model profile: {name!r}")

    if os.getenv("LLM_CACHE", "").strip().lower() in {"1", "true", "yes"}:
        return CachedLLMAdapter(adapter)
    return adapter


__all__ = [
    "CachedLLMAdapter",
    "LLMAdapter",
    "LLMConfigurationError",
    "LLMError",
    "LLMResponseError",
    "MockLLMAdapter",
    "OpenAICompatibleAdapter",
    "extract_json_object",
    "resolve_adapter_from_env",
]
