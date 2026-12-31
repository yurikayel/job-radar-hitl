"""Pluggable structured LLM provider interface with strict schema validation and retry."""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import httpx

from .grounding_rules import is_metrics_todo_id
from .retrieval import EvidenceItem

TAILORING_SELECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["angle", "selected_source_ids", "rationale"],
    "additionalProperties": False,
    "properties": {
        "angle": {"type": "string", "enum": ["fintech_payments", "platform_sdk_kmp", "senior_android_general"]},
        "selected_source_ids": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
}


_SECRET_QUERY_RE = re.compile(r"([?&](?:key|api_key|token|access_token)=)[^&\s\"'()\[\]]+", re.IGNORECASE)
_SECRET_KV_RE = re.compile(
    r"(?<![?&])\b((?:[A-Za-z0-9]+_)*(?:api_?key|access_token|bot_token|auth_token|secret_key|token|key)['\"]?\s*[=:]\s*['\"]?)[^\s&,;\"'()\[\]]+",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"',;\])]+", re.IGNORECASE)
_TELEGRAM_BOT_RE = re.compile(r"(/bot)(?:[0-9]+:[^/\s?&\"'()\[\]]+|[^/\s?&\"'()\[\]]+(?=/))", re.IGNORECASE)
_DISCORD_WEBHOOK_RE = re.compile(r"(/api/webhooks/[^/\s?&\"'()\[\]]+/)[^/\s?&\"'()\[\]]+", re.IGNORECASE)


def redact_secrets(text: str) -> str:
    """Strip API key query params, key=value pairs, Bearer tokens, and bot/webhook URL tokens."""
    cleaned = _SECRET_QUERY_RE.sub(r"\1[REDACTED]", text)
    cleaned = _SECRET_KV_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _TELEGRAM_BOT_RE.sub(r"\1[REDACTED]", cleaned)
    return _DISCORD_WEBHOOK_RE.sub(r"\1[REDACTED]", cleaned)


class StructuredOutputError(ValueError):
    """Raised when an LLM response is invalid JSON or violates the required schema."""


@dataclass(frozen=True)
class LLMResponse:
    """Validated structured response metadata."""

    provider: str
    model: str
    parsed: dict[str, Any]
    raw_text: str
    attempts: int
    used_fallback: bool = False


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> None:
    expected = schema.get("type")
    if isinstance(expected, str) and not _matches_type(value, expected):
        raise StructuredOutputError(f"{path}: expected type '{expected}', got '{type(value).__name__}'")
    if "enum" in schema and value not in schema["enum"]:
        raise StructuredOutputError(f"{path}: value '{value}' not in enum {schema['enum']}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for idx, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{idx}]")
    if isinstance(value, dict):
        _validate_object(value, schema, path)


def _validate_object(obj: dict[str, Any], schema: dict[str, Any], path: str) -> None:
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in obj:
            raise StructuredOutputError(f"{path}: missing required key '{key}'")
    if schema.get("additionalProperties") is False:
        extra = set(obj.keys()) - set(props.keys())
        if extra:
            raise StructuredOutputError(f"{path}: unexpected keys {sorted(extra)}")
    for key, sub_schema in props.items():
        if key in obj:
            _validate_value(obj[key], sub_schema, f"{path}.{key}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise StructuredOutputError(f"Duplicate JSON key '{key}' in structured output.")
        obj[key] = value
    return obj


def validate_selected_source_ids(
    selected_source_ids: list[str],
    allowed_source_ids: Collection[str],
) -> None:
    """Reject metrics_todo:* citations (including obfuscated variants) and unknown source_ids."""
    allowed = {sid for sid in allowed_source_ids if not is_metrics_todo_id(sid)}
    for sid in selected_source_ids:
        if is_metrics_todo_id(sid):
            raise StructuredOutputError(f"Disallowed metrics_todo citation: '{sid}'")
        if sid not in allowed:
            raise StructuredOutputError(f"Unknown source_id not in retrieved allow-list: '{sid}'")


def parse_and_validate_json(
    raw_text: str,
    schema: dict[str, Any],
    allowed_source_ids: Collection[str] | None = None,
) -> dict[str, Any]:
    """Parse JSON string and strictly validate against a JSON Schema subset and optional source_id allow-list."""
    try:
        parsed = json.loads(raw_text, object_pairs_hook=_reject_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(f"Invalid JSON from LLM provider: {exc}") from exc
    if not isinstance(parsed, dict):
        raise StructuredOutputError("Top-level structured output must be a JSON object.")
    _validate_value(parsed, schema, "$")
    if allowed_source_ids is not None:
        raw_ids = parsed.get("selected_source_ids")
        if isinstance(raw_ids, list) and all(isinstance(item, str) for item in raw_ids):
            validate_selected_source_ids(raw_ids, allowed_source_ids)
    return parsed


class LLMProvider(ABC):
    """Abstract interface for structured-output LLM providers."""

    provider_name: str = "abstract"
    model_name: str = "unknown"

    @abstractmethod
    def complete_raw(self, prompt: str, schema: dict[str, Any]) -> str:
        """Return raw JSON text response matching schema."""


class OfflineDeterministicLLMProvider(LLMProvider):
    """Deterministic offline provider selecting verified evidence IDs with zero API calls."""

    provider_name = "offline-deterministic"
    model_name = "rule-rrf-v1"

    def __init__(self, evidence: list[EvidenceItem], angle: str = "senior_android_general") -> None:
        self._evidence = list(evidence)
        self._angle = angle

    def complete_raw(self, prompt: str, schema: dict[str, Any]) -> str:
        """Emit deterministic JSON matching TAILORING_SELECTION_SCHEMA from retrieved chunks."""
        exp_ids = [item.source_id for item in self._evidence if item.kind == "experience_bullet"]
        selected = exp_ids or [item.source_id for item in self._evidence]
        payload = {
            "angle": self._angle,
            "selected_source_ids": selected,
            "rationale": f"Offline deterministic selection of {len(selected)} RRF-ranked verified chunks.",
        }
        return json.dumps(payload, ensure_ascii=False)


class OpenAICompatibleLLMProvider(LLMProvider):
    """Optional OpenAI-compatible HTTP JSON-mode LLM adapter via httpx."""

    provider_name = "openai-compatible"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def complete_raw(self, prompt: str, schema: dict[str, Any]) -> str:
        """Call /chat/completions expecting strict JSON output."""
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAICompatibleLLMProvider.")
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model_name,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": f"Respond strictly with JSON matching schema: {json.dumps(schema)}"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
        }
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
                resp.raise_for_status()
                return str(resp.json()["choices"][0]["message"]["content"])
        except httpx.HTTPError as exc:
            raise httpx.HTTPError(redact_secrets(str(exc))) from None


class GeminiLLMProvider(LLMProvider):
    """Optional Gemini generateContent JSON-mode adapter via httpx."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-2.0-flash",
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.model_name = model
        self.timeout = timeout
        self._transport = transport

    def complete_raw(self, prompt: str, schema: dict[str, Any]) -> str:
        """Call Gemini generateContent expecting JSON matching schema."""
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for GeminiLLMProvider.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        body = {
            "contents": [{"parts": [{"text": f"{prompt}\n\nJSON Schema:\n{json.dumps(schema)}"}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
        }
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                resp = client.post(url, params={"key": self.api_key}, json=body)
                resp.raise_for_status()
                candidates = resp.json().get("candidates", [])
                return str(candidates[0]["content"]["parts"][0]["text"])
        except httpx.HTTPError as exc:
            raise httpx.HTTPError(redact_secrets(str(exc))) from None


def _attempt_fallback(
    fallback_provider: LLMProvider | None,
    prompt: str,
    schema: dict[str, Any],
    attempts: int,
    allowed_source_ids: Collection[str] | None = None,
) -> LLMResponse:
    if fallback_provider is None:
        raise StructuredOutputError(f"Structured output failed after {attempts} attempts.")
    raw = fallback_provider.complete_raw(prompt, schema)
    parsed = parse_and_validate_json(raw, schema, allowed_source_ids=allowed_source_ids)
    return LLMResponse(fallback_provider.provider_name, fallback_provider.model_name, parsed, raw, attempts, True)


def _run_structured_retries(
    provider: LLMProvider,
    prompt: str,
    schema: dict[str, Any],
    max_retries: int,
    allowed_source_ids: Collection[str] | None,
) -> tuple[LLMResponse | None, Exception | None]:
    last_error: Exception | None = None
    active_prompt = prompt
    for attempt in range(1, max_retries + 2):
        try:
            raw = provider.complete_raw(active_prompt, schema)
            parsed = parse_and_validate_json(raw, schema, allowed_source_ids=allowed_source_ids)
            return LLMResponse(provider.provider_name, provider.model_name, parsed, raw, attempt, False), None
        except (StructuredOutputError, httpx.HTTPError, RuntimeError, KeyError, IndexError) as exc:
            last_error = exc
            safe_exc = redact_secrets(str(exc))
            active_prompt = f"{prompt}\n\nPrevious attempt failed validation: {safe_exc}. Return strictly valid JSON."
            if attempt <= max_retries and isinstance(exc, httpx.HTTPError):
                time.sleep(0.05 * attempt)
    return None, last_error


def generate_structured_with_retry(
    provider: LLMProvider,
    prompt: str,
    schema: dict[str, Any],
    max_retries: int = 2,
    fallback_provider: LLMProvider | None = None,
) -> LLMResponse:
    """Invoke provider with controlled retries, schema validation, and optional deterministic fallback."""
    response, last_error = _run_structured_retries(provider, prompt, schema, max_retries, None)
    if response is not None:
        return response
    if fallback_provider is not None:
        return _attempt_fallback(fallback_provider, prompt, schema, max_retries + 1)
    raise StructuredOutputError(
        f"Structured output failed after {max_retries + 1} attempts: {redact_secrets(str(last_error))}"
    )


def generate_tailoring_selection(
    provider: LLMProvider,
    prompt: str,
    allowed_source_ids: Collection[str],
    max_retries: int = 2,
    fallback_provider: LLMProvider | None = None,
) -> LLMResponse:
    """Select tailoring source_ids with schema validation and strict allow-list enforcement."""
    schema = TAILORING_SELECTION_SCHEMA
    response, last_error = _run_structured_retries(provider, prompt, schema, max_retries, allowed_source_ids)
    if response is not None:
        return response
    if fallback_provider is not None:
        return _attempt_fallback(fallback_provider, prompt, schema, max_retries + 1, allowed_source_ids)
    raise StructuredOutputError(
        f"Tailoring selection failed after {max_retries + 1} attempts: {redact_secrets(str(last_error))}"
    )


def build_default_llm_provider(evidence: list[EvidenceItem], angle: str) -> LLMProvider:
    """Return configured API provider when explicitly opted in, else deterministic offline provider."""
    choice = os.environ.get("JOB_RADAR_LLM_PROVIDER", "offline").strip().lower()
    if choice == "openai" and os.environ.get("OPENAI_API_KEY"):
        return OpenAICompatibleLLMProvider()
    if choice == "gemini" and os.environ.get("GEMINI_API_KEY"):
        return GeminiLLMProvider()
    return OfflineDeterministicLLMProvider(evidence=evidence, angle=angle)
