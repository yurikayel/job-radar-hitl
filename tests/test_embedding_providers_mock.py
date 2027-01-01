"""Offline contract tests for optional embedding adapters using injected httpx.MockTransport."""

from __future__ import annotations

import json
import traceback
from typing import Any

import httpx
import pytest

from job_radar.retrieval import EmbeddingProvider, GeminiEmbeddingProvider, OpenAIEmbeddingProvider

SYNTH_OPENAI_KEY = "SYNTH_OPENAI_EMBED_KEY_01"
SYNTH_GEMINI_KEY = "SYNTH_GEMINI_EMBED_KEY_02"
SAMPLE_TEXTS = ["android kotlin architecture", "offline-first payments sdk"]
EXPECTED_VECTORS = [[0.1, 0.2], [0.3, 0.4]]


def _synthetic_key(provider_kind: str) -> str:
    return SYNTH_OPENAI_KEY if provider_kind == "openai" else SYNTH_GEMINI_KEY


def _make_provider(
    provider_kind: str,
    transport: httpx.BaseTransport,
    api_key: str | None = None,
) -> EmbeddingProvider:
    key = _synthetic_key(provider_kind) if api_key is None else api_key
    if provider_kind == "openai":
        return OpenAIEmbeddingProvider(api_key=key, transport=transport)
    return GeminiEmbeddingProvider(api_key=key, transport=transport)


def _batch_response(provider_kind: str, request: httpx.Request) -> httpx.Response:
    if provider_kind == "openai":
        body = {
            "data": [
                {"index": 1, "embedding": EXPECTED_VECTORS[1]},
                {"index": 0, "embedding": EXPECTED_VECTORS[0]},
            ]
        }
    else:
        body = {"embeddings": [{"values": vec} for vec in EXPECTED_VECTORS]}
    return httpx.Response(200, json=body, request=request)


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_embedding_provider_returns_valid_batch_embeddings(provider_kind: str) -> None:
    """Both embedding adapters return ordered batch vectors and send expected auth/query payloads."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _batch_response(provider_kind, request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    vectors = provider.embed_texts(SAMPLE_TEXTS)

    assert len(seen) == 1
    assert vectors == EXPECTED_VECTORS
    payload: dict[str, Any] = json.loads(seen[0].content.decode("utf-8"))
    if provider_kind == "openai":
        assert seen[0].url.path == "/v1/embeddings"
        assert seen[0].headers["authorization"] == f"Bearer {SYNTH_OPENAI_KEY}"
        assert payload == {"model": "text-embedding-3-small", "input": SAMPLE_TEXTS}
    else:
        assert seen[0].url.path.endswith(":batchEmbedContents")
        assert seen[0].url.params["key"] == SYNTH_GEMINI_KEY
        assert len(payload["requests"]) == len(SAMPLE_TEXTS)


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_embedding_provider_requires_api_key_without_sending_request(provider_kind: str) -> None:
    """Missing API key raises RuntimeError before invoking MockTransport."""
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _batch_response(provider_kind, request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler), api_key="")
    with pytest.raises(RuntimeError, match="API_KEY is required"):
        provider.embed_texts(SAMPLE_TEXTS)
    assert called is False


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
@pytest.mark.parametrize("status_code", [429, 500])
def test_embedding_provider_redacts_secrets_on_http_429_and_500(provider_kind: str, status_code: int) -> None:
    """HTTP 429 and 500 errors redact synthetic keys and ?key= params with no chained cause."""
    secret = _synthetic_key(provider_kind)

    def handler(request: httpx.Request) -> httpx.Response:
        body = f"upstream {status_code} for {request.url} api_key={secret} Bearer {secret}"
        return httpx.Response(status_code, text=body, request=request)

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPError) as exc_info:
        provider.embed_texts(SAMPLE_TEXTS)

    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert secret not in str(exc_info.value)
    assert secret not in repr(exc_info.value)
    assert secret not in formatted_tb
    assert f"key={secret}" not in formatted_tb
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True


@pytest.mark.parametrize("provider_kind", ["openai", "gemini"])
def test_embedding_provider_redacts_secrets_in_httpx_error_message(provider_kind: str) -> None:
    """Transport errors embedding Bearer tokens or api_key params are redacted with no chained cause."""
    secret = _synthetic_key(provider_kind)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"proxy auth failed for {request.url} api_key={secret} Bearer {secret}")

    provider = _make_provider(provider_kind, httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPError) as exc_info:
        provider.embed_texts(SAMPLE_TEXTS)

    formatted_tb = "".join(traceback.format_exception(exc_info.value))
    assert secret not in str(exc_info.value)
    assert secret not in repr(exc_info.value)
    assert secret not in formatted_tb
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
