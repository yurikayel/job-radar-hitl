"""Offline contract tests for optional cloud LLM adapters using injected httpx.MockTransport."""

from __future__ import annotations

import json
import traceback
from typing import Any

import httpx
import pytest

from job_radar.llm import (
    TAILORING_SELECTION_SCHEMA,
    GeminiLLMProvider,
    LLMProvider,
    OpenAICompatibleLLMProvider,
    StructuredOutputError,
    generate_tailoring_selection,
)

ALLOWED_IDS = ("exp:acme_fintech:acme_sdk_mod", "exp:cobalt_payments:cobalt_security")
SYNTH_OPENAI_KEY = "SYNTH_OPENAI_MOCK_KEY_01"
SYNTH_GEMINI_KEY = "SYNTH_GEMINI_MOCK_KEY_02"
VALID_SELECTION = json.dumps(
    {
        "angle": "platform_sdk_kmp",
        "selected_source_ids": [ALLOWED_IDS[0]],
        "rationale": "Matched SDK modularization evidence.",
    }
)


def _envelope_response(provider_kind: str, content: str, request: httpx.Request) -> httpx.Response:
    if provider_kind == "openai":
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]}, request=request)
    return httpx.Response(
        200,
        json={"candidates": [{"content": {"parts": [{"text": content}]}}]},
        request=request,
    )


def _make_provider(provider_kind: str, transport: httpx.BaseTransport) -> LLMProvider:
    if provider_kind == "openai":
        return OpenAICompatibleLLMProvider(
            api_key=SYNTH_OPENAI_KEY,
            base_url="https://mock.openai.example/v1",
            transport=transport,
        )
    return GeminiLLMProvider(api_key=SYNTH_GEMINI_KEY, transport=transport)


def _synthetic_key(provider_kind: str) -> str:
    return SYNTH_OPENAI_KEY if provider_kind == "openai" else SYNTH_GEMINI_KEY


def _extract_prompt(provider_kind: str, request: httpx.Request) -> str:
    payload: dict[str, Any] = json.loads(request.content.decode("utf-8"))
    if provider_kind == "openai":
        return str(payload["messages"][1]["content"])
    return str(payload["contents"][0]["parts"][0]["text"])


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_cloud_provider_parses_valid_structured_json(provider_kind: str) -> None:
    """Both cloud adapters return validated structured JSON through MockTransport injection."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _envelope_response(provider_kind, VALID_SELECTION, request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    result = generate_tailoring_selection(provider, "Select verified bullets", ALLOWED_IDS, max_retries=1)

    assert len(seen) == 1
    assert result.attempts == 1 and result.used_fallback is False
    assert result.parsed == json.loads(VALID_SELECTION)
    if provider_kind == "openai":
        assert seen[0].url.path == "/v1/chat/completions"
        assert seen[0].headers["authorization"] == f"Bearer {SYNTH_OPENAI_KEY}"
    else:
        assert seen[0].url.path.endswith(":generateContent")
        assert seen[0].url.params["key"] == SYNTH_GEMINI_KEY


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_cloud_provider_retries_invalid_json_with_feedback_then_succeeds(provider_kind: str) -> None:
    """Malformed JSON on attempt 1 feeds validation error back and succeeds on attempt 2."""
    prompts: list[str] = []
    replies = ["{not-valid-json", VALID_SELECTION]

    def handler(request: httpx.Request) -> httpx.Response:
        prompts.append(_extract_prompt(provider_kind, request))
        return _envelope_response(provider_kind, replies[len(prompts) - 1], request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    result = generate_tailoring_selection(provider, "Select verified bullets", ALLOWED_IDS, max_retries=2)

    assert len(prompts) == 2
    assert result.attempts == 2 and result.used_fallback is False
    assert "Previous attempt failed validation:" in prompts[1]
    assert result.parsed["selected_source_ids"] == [ALLOWED_IDS[0]]


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_cloud_provider_fails_closed_after_retry_exhaustion(provider_kind: str) -> None:
    """Repeated invalid JSON exhausts max_retries and raises StructuredOutputError."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _envelope_response(provider_kind, "{still-broken", request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    with pytest.raises(StructuredOutputError, match="failed after 2 attempts"):
        generate_tailoring_selection(provider, "Select verified bullets", ALLOWED_IDS, max_retries=1)
    assert calls == 2


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
@pytest.mark.parametrize("status_code", [429, 500])
def test_cloud_provider_redacts_secrets_on_http_429_and_500(provider_kind: str, status_code: int) -> None:
    """HTTP 429 and 500 errors redact synthetic keys and ?key= params with no chained cause."""
    secret = _synthetic_key(provider_kind)

    def handler(request: httpx.Request) -> httpx.Response:
        body = f"upstream {status_code} for {request.url} api_key={secret} Bearer {secret}"
        return httpx.Response(status_code, text=body, request=request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPError) as direct_exc:
        provider.complete_raw("Select bullets", TAILORING_SELECTION_SCHEMA)

    formatted_tb = "".join(traceback.format_exception(direct_exc.value))
    assert secret not in str(direct_exc.value)
    assert secret not in repr(direct_exc.value)
    assert secret not in formatted_tb
    assert f"key={secret}" not in formatted_tb
    assert direct_exc.value.__cause__ is None
    assert direct_exc.value.__suppress_context__ is True

    with pytest.raises(StructuredOutputError) as retry_exc:
        generate_tailoring_selection(provider, "Select bullets", ALLOWED_IDS, max_retries=0)
    assert secret not in str(retry_exc.value)


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_cloud_provider_redacts_secrets_in_httpx_error_message(provider_kind: str) -> None:
    """Transport errors embedding Bearer tokens or api_key params are redacted with no chained cause."""
    secret = _synthetic_key(provider_kind)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"proxy auth failed for {request.url} api_key={secret} Bearer {secret}")

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPError) as exc_info:
        provider.complete_raw("Select bullets", TAILORING_SELECTION_SCHEMA)

    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert secret not in str(exc_info.value)
    assert secret not in repr(exc_info.value)
    assert secret not in formatted_tb
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
@pytest.mark.parametrize(
    ("bad_id", "expected_match"),
    [
        ("exp:acme_fintech:hallucinated_bullet", "Unknown source_id"),
        ("metrics_todo:acme_fintech:latency", "Disallowed metrics_todo"),
    ],
)
def test_cloud_provider_allow_list_rejects_hallucinated_and_metrics_todo_ids(
    provider_kind: str, bad_id: str, expected_match: str
) -> None:
    """Fail-closed allow-list rejects unknown and metrics_todo:* IDs from mocked cloud JSON."""
    payload = json.dumps(
        {
            "angle": "fintech_payments",
            "selected_source_ids": [bad_id],
            "rationale": "Attempted ungrounded citation.",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return _envelope_response(provider_kind, payload, request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    with pytest.raises(StructuredOutputError, match=expected_match):
        generate_tailoring_selection(provider, "Select verified bullets", ALLOWED_IDS, max_retries=0)


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_cloud_provider_requires_api_key_without_sending_request(provider_kind: str) -> None:
    """Missing API key raises RuntimeError before invoking MockTransport."""
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _envelope_response(provider_kind, VALID_SELECTION, request)

    transport = httpx.MockTransport(handler)
    provider: LLMProvider = (
        OpenAICompatibleLLMProvider(api_key="", transport=transport)
        if provider_kind == "openai"
        else GeminiLLMProvider(api_key="", transport=transport)
    )
    with pytest.raises(RuntimeError, match="API_KEY is required"):
        provider.complete_raw("Select bullets", TAILORING_SELECTION_SCHEMA)
    assert called is False
