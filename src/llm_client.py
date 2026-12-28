"""OpenAI-compatible LLM client wrapper.

Every model is queried through the OpenAI Chat Completions API using its own base_url +
key, so adding a provider is purely a `.env` change. Provides:
  - automatic retry with exponential backoff on transient errors (tenacity)
  - a uniform `LLMResult` (text, usage, latency, ok/error) so one bad call never crashes a
    stage — failures come back as `ok=False` rows instead of exceptions
  - a tolerant JSON parser for the judge's structured verdicts
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from src.config import Config, ResolvedModel

# Exceptions worth retrying (transient): timeouts, dropped connections, 429s, 5xx errors.
_RETRYABLE = (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)


@dataclass
class LLMResult:
    """Uniform result of one chat completion attempt.

    Token counts come straight from the provider's `usage` field — the ACTUAL counts the
    provider reports, not a local estimate. `reasoning_tokens` is populated only for
    reasoning models that expose it, and is a subset of `completion_tokens`.
    """

    text: str
    model_id: str
    finish_reason: str = ""
    latency_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    ok: bool = True
    error: str = ""


@dataclass
class LLMClient:
    """Caches one OpenAI client per model and runs completions with retry."""

    cfg: Config
    _clients: dict[str, OpenAI] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def _client_for(self, m: ResolvedModel) -> OpenAI:
        with self._lock:
            if m.model_id not in self._clients:
                self._clients[m.model_id] = OpenAI(
                    base_url=m.base_url,
                    api_key=m.api_key,
                    timeout=self.cfg.request_timeout,
                    max_retries=0,  # we manage retries ourselves via tenacity
                )
            return self._clients[m.model_id]

    def _effective_temperature(self, m: ResolvedModel, requested: float | None) -> float | None:
        """Resolve the temperature to send, or None to omit it entirely.

        Precedence: a model that opts out (`OMIT_TEMPERATURE`) sends nothing; a model with a
        pinned `TEMPERATURE` always sends that; otherwise the caller's value wins, where
        None still means "don't send it" so the model uses its own default.
        """
        if m.omit_temperature:
            return None
        if m.temperature is not None:
            return m.temperature
        return requested

    def complete(
        self,
        model_id: str,
        *,
        user: str,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResult:
        """Run one completion. Never raises for model/API errors — returns ok=False instead.

        `temperature=None` omits the parameter so the model uses its own default.
        `max_tokens=None` omits the output cap so each model can produce its full answer and
        reasoning — models reason for very different lengths, and a shared cap would truncate
        the slow thinkers and quietly score them wrong.
        """
        m = self.cfg.model(model_id)
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        eff_temp = self._effective_temperature(m, temperature)

        @retry(
            retry=retry_if_exception_type(_RETRYABLE),
            wait=wait_random_exponential(
                multiplier=self.cfg.retry_backoff_seconds, max=self.cfg.retry_max_backoff
            ),
            stop=stop_after_attempt(max(1, self.cfg.max_retry_attempts)),
            reraise=True,
        )
        def _call() -> Any:
            kwargs: dict[str, Any] = {"model": m.model_id, "messages": messages}
            if eff_temp is not None:
                kwargs["temperature"] = eff_temp
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            return self._client_for(m).chat.completions.create(**kwargs)

        started = time.monotonic()
        try:
            resp = _call()
        except (APIStatusError, *_RETRYABLE) as exc:  # retries exhausted, or a hard status
            return LLMResult("", m.model_id, ok=False, latency_s=round(time.monotonic() - started, 3),
                             error=f"{type(exc).__name__}: {exc}"[:500])
        except Exception as exc:  # noqa: BLE001 - last-resort guard so a stage never dies
            return LLMResult("", m.model_id, ok=False, latency_s=round(time.monotonic() - started, 3),
                             error=f"{type(exc).__name__}: {exc}"[:500])
        latency = round(time.monotonic() - started, 3)

        if not getattr(resp, "choices", None):
            return LLMResult("", m.model_id, ok=False, latency_s=latency,
                             error="provider returned no choices")
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        prompt_tokens = _usage_get(usage, "prompt_tokens")
        completion_tokens = _usage_get(usage, "completion_tokens")
        total_tokens = _usage_get(usage, "total_tokens") or (prompt_tokens + completion_tokens)
        details = getattr(usage, "completion_tokens_details", None)
        return LLMResult(
            text=(getattr(choice.message, "content", None) or "").strip(),
            model_id=m.model_id,
            finish_reason=getattr(choice, "finish_reason", "") or "",
            latency_s=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=_usage_get(details, "reasoning_tokens"),
            total_tokens=total_tokens,
        )


def _usage_get(obj: Any, name: str) -> int:
    """Read a token count from a usage object/dict, tolerating either shape. 0 if absent."""
    if obj is None:
        return 0
    if isinstance(obj, dict):
        value = obj.get(name)
    else:
        value = getattr(obj, name, 0)
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json(text: str) -> dict[str, Any] | None:
    """Best-effort JSON extraction from a model reply.

    Judges routinely wrap their verdict in ```json fences or a sentence of preamble, so a
    strict `json.loads` would throw away otherwise-valid gradings. Returns None if nothing
    JSON-shaped is found.
    """
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).rsplit("```", 1)[0].strip()
    candidates = [cleaned]
    match = _JSON_BLOCK.search(cleaned)
    if match:
        candidates.append(match.group(0))
    for candidate in candidates:
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None
