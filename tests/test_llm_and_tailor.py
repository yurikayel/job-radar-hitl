"""Tests for pluggable LLM structured output, secret redaction, tailoring citations, and page enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from job_radar.db import connect, init_db, upsert_job
from job_radar.filters import make_dedup_hash
from job_radar.grounding import (
    audit_cited_claim,
    audit_company_attribution,
    audit_resume_facts,
)
from job_radar.llm import (
    TAILORING_SELECTION_SCHEMA,
    GeminiLLMProvider,
    LLMProvider,
    OfflineDeterministicLLMProvider,
    OpenAICompatibleLLMProvider,
    StructuredOutputError,
    generate_structured_with_retry,
    parse_and_validate_json,
    redact_secrets,
)
from job_radar.retrieval import (
    GeminiEmbeddingProvider,
    HybridRetriever,
    OpenAIEmbeddingProvider,
    chunk_profile,
)
from job_radar.tailor import (
    build_tailored_html_with_citations,
    load_profile,
    tailor_for_job,
    tailor_for_job_traced,
)
from job_radar.telemetry import load_spans_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "job_radar"
EXAMPLE_PROFILE = REPO_ROOT / "examples" / "profile.example.yaml"


class _FlakyLLM(LLMProvider):
    provider_name = "flaky-test"
    model_name = "mock-1"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete_raw(self, prompt: str, schema: dict[str, Any]) -> str:
        self.calls += 1
        return self._responses[min(self.calls - 1, len(self._responses) - 1)]


def test_structured_llm_retry_fallback_and_validation() -> None:
    """Retry recovers from malformed JSON and falls back deterministically when exhausted."""
    profile = load_profile(EXAMPLE_PROFILE)
    evidence = HybridRetriever.from_profile(profile).retrieve(
        "Kotlin Compose SDK", top_k=3, kind_filter="experience_bullet"
    )
    valid_json = (
        '{"angle": "platform_sdk_kmp", "selected_source_ids": ["exp:acme_fintech:acme_sdk_mod"], "rationale": "ok"}'
    )

    flaky = _FlakyLLM(["not-json", valid_json])
    recovered = generate_structured_with_retry(flaky, "Select bullets", TAILORING_SELECTION_SCHEMA, max_retries=2)
    assert recovered.attempts == 2 and not recovered.used_fallback

    broken = _FlakyLLM(["{bad", "{still-bad"])
    with pytest.raises(StructuredOutputError):
        generate_structured_with_retry(broken, "Select bullets", TAILORING_SELECTION_SCHEMA, max_retries=1)

    fallback = OfflineDeterministicLLMProvider(evidence, angle="fintech_payments")
    rescued = generate_structured_with_retry(
        broken, "Select bullets", TAILORING_SELECTION_SCHEMA, max_retries=1, fallback_provider=fallback
    )
    assert rescued.used_fallback is True
    assert parse_and_validate_json(rescued.raw_text, TAILORING_SELECTION_SCHEMA)["angle"] == "fintech_payments"


def test_citations_cross_company_audit_and_page_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Generated bullets carry citations, cross-company leaks fail, and pages != 1 raises."""
    profile = load_profile(EXAMPLE_PROFILE)
    job = {
        "id": 1,
        "company": "Acme FinTech",
        "title": "Senior Android Engineer",
        "geo_bucket": "INTL_ELIGIBLE",
        "jd_raw": "Kotlin Compose payments",
    }
    pack = build_tailored_html_with_citations(job, profile)
    assert len(pack["citations"]) >= 6
    assert all(b["citations"] for b in pack["selected_bullets"])
    assert audit_resume_facts(pack["html"], profile) == []

    leak = audit_company_attribution([{"company": "Cobalt Payments", "text": "Served 10M+ downloads."}], profile)
    assert any("cross_company_metric:Cobalt Payments:10M+" in item for item in leak)

    chunks = {c.source_id: c.text for c in chunk_profile(profile)}
    assert (
        audit_cited_claim(
            "Implemented Android Keystore token storage.", ["exp:cobalt_payments:cobalt_security"], chunks, profile
        )
        == []
    )
    assert audit_cited_claim("Served 10M+ downloads.", ["exp:cobalt_payments:cobalt_security"], chunks, profile) == [
        "10M+"
    ]

    db_file = tmp_path / "jobs.db"
    init_db(db_file, PKG_DIR / "schema.sql")
    monkeypatch.setattr("job_radar.tailor.render_pdf_one_page", lambda h, p: (p.write_bytes(b"%PDF-mock"), 2)[1])
    with connect(db_file) as conn:
        job_id, _ = upsert_job(
            conn,
            {
                "company": "Acme FinTech",
                "dedup_hash": make_dedup_hash("Acme FinTech", "Senior Android Engineer"),
                "title": "Senior Android Engineer",
                "apply_url": "https://example.com/1",
                "source_channel": "direct_ats",
                "geo_bucket": "INTL_ELIGIBLE",
                "fit_score": 85,
                "keyword_overlap_pct": 50.0,
                "hard_blockers": [],
                "jd_raw": "Kotlin Compose",
            },
        )
        with pytest.raises(ValueError, match="expected 1 page, got 2"):
            tailor_for_job(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE)


def test_tailor_for_job_traced_exports_jsonl_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """tailor_for_job_traced exports retrieve, grounding_audit, and pdf_render spans."""
    db_file = tmp_path / "traced.db"
    trace_out = tmp_path / "tailor_trace.jsonl"
    init_db(db_file, PKG_DIR / "schema.sql")
    monkeypatch.setattr("job_radar.tailor.render_pdf_one_page", lambda h, p: (p.write_bytes(b"%PDF-mock"), 1)[1])
    with connect(db_file) as conn:
        job_id, _ = upsert_job(
            conn,
            {
                "company": "Acme FinTech",
                "dedup_hash": make_dedup_hash("Acme FinTech", "Senior Android Engineer"),
                "title": "Senior Android Engineer",
                "apply_url": "https://example.com/2",
                "source_channel": "direct_ats",
                "geo_bucket": "INTL_ELIGIBLE",
                "fit_score": 85,
                "keyword_overlap_pct": 50.0,
                "hard_blockers": [],
                "jd_raw": "Kotlin Compose payments",
            },
        )
        result = tailor_for_job_traced(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE, trace_out=trace_out)
    assert result["pages"] == 1
    spans = load_spans_jsonl(trace_out)
    assert [s["name"] for s in spans] == ["retrieve", "grounding_audit", "pdf_render"]
    assert all(s["status"] == "ok" for s in spans)


def test_tailor_for_job_traced_blocks_ungrounded_before_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ungrounded facts raise ValueError inside tailor_for_job_traced before PDF rendering or DB logging."""
    db_file = tmp_path / "blocked.db"
    trace_out = tmp_path / "blocked_trace.jsonl"
    init_db(db_file, PKG_DIR / "schema.sql")
    bad_pack = {
        "html": "<html><body><p>Served 999K+ fake users.</p></body></html>",
        "lang": "en",
        "angle": "senior_android_general",
        "bullet_ids": ["b1"],
        "selected_bullets": [{"id": "b1", "citations": ["exp:acme_fintech:acme_sdk_mod"]}],
        "citations": ["exp:acme_fintech:acme_sdk_mod"],
    }

    def _forbid_pdf(html_path: Path, pdf_path: Path) -> int:
        raise AssertionError("render_pdf_one_page must not be called when grounding fails")

    monkeypatch.setattr("job_radar.tailor.build_tailored_html_with_citations", lambda job, profile: bad_pack)
    monkeypatch.setattr("job_radar.tailor.render_pdf_one_page", _forbid_pdf)
    with connect(db_file) as conn:
        job_id, _ = upsert_job(
            conn,
            {
                "company": "Acme FinTech",
                "dedup_hash": make_dedup_hash("Acme FinTech", "Senior Android Engineer"),
                "title": "Senior Android Engineer",
                "apply_url": "https://example.com/blocked",
                "source_channel": "direct_ats",
                "geo_bucket": "INTL_ELIGIBLE",
                "fit_score": 85,
                "keyword_overlap_pct": 50.0,
                "hard_blockers": [],
                "jd_raw": "Kotlin Compose payments",
            },
        )
        with pytest.raises(ValueError, match="Fact audit failed"):
            tailor_for_job_traced(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE, trace_out=trace_out)
        assert conn.execute("SELECT COUNT(*) FROM resume_versions").fetchone()[0] == 0
    spans = load_spans_jsonl(trace_out)
    assert [s["name"] for s in spans] == ["retrieve", "grounding_audit"]
    assert spans[1]["status"] == "error"
    assert spans[1]["attrs"]["violations"] >= 1


def test_redact_secrets_strips_keys_and_bearer_tokens() -> None:
    """redact_secrets removes query params, key=value pairs, Bearer, and bot/webhook URL tokens."""
    samples = [
        "GET https://example.com/v1?key=SECRET_TEST_TOKEN&alt=json",
        "POST https://example.com/v1?foo=1&api_key=SECRET_TEST_TOKEN",
        "GET https://example.com/v1?access_token=SECRET_TEST_TOKEN&alt=json",
        "error detail api_key=SECRET_TEST_TOKEN trailing",
        'payload {"api_key": "SECRET_TEST_TOKEN"}',
        "Authorization: Bearer SECRET_TEST_TOKEN failed",
        "POST https://api.telegram.org/bot123456:SECRET_TEST_TOKEN/sendMessage failed",
        "POST https://api.telegram.org/botSECRET_TEST_TOKEN/sendMessage failed",
        "POST https://discord.com/api/webhooks/987654321/SECRET_TEST_TOKEN?wait=true failed",
    ]
    for sample in samples:
        redacted = redact_secrets(sample)
        assert "SECRET_TEST_TOKEN" not in redacted, f"leak in: {redacted}"
        assert "[REDACTED]" in redacted
    assert "/bot[REDACTED]/sendMessage" in redact_secrets(samples[-3])
    assert "/api/webhooks/987654321/[REDACTED]?wait=true" in redact_secrets(samples[-1])
    assert redact_secrets("https://example.com/bots") == "https://example.com/bots"


def test_api_providers_redact_secrets_on_httpx_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gemini/OpenAI adapters never expose ?key= or Bearer tokens on ConnectError or HTTP 4xx/5xx."""
    secret = "SECRET_TEST_TOKEN"
    real_client = httpx.Client

    def _make_client_factory(handler: Any) -> Any:
        transport = httpx.MockTransport(handler)
        return lambda *args, **kwargs: real_client(transport=transport)

    def _status_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text=f"unauthorized for {request.url}", request=request)

    def _status_500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"boom {request.url}", request=request)

    def _connect_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed connecting to {request.url}", request=request)

    for handler in (_connect_err, _status_401, _status_500):
        monkeypatch.setattr("httpx.Client", _make_client_factory(handler))
        for call in (
            lambda: GeminiLLMProvider(api_key=secret).complete_raw("hi", TAILORING_SELECTION_SCHEMA),
            lambda: GeminiEmbeddingProvider(api_key=secret).embed_texts(["hi"]),
            lambda: OpenAICompatibleLLMProvider(api_key=secret).complete_raw("hi", TAILORING_SELECTION_SCHEMA),
            lambda: OpenAIEmbeddingProvider(api_key=secret).embed_texts(["hi"]),
        ):
            with pytest.raises(httpx.HTTPError) as exc_info:
                call()
            assert secret not in str(exc_info.value)
            assert secret not in repr(exc_info.value)
            assert exc_info.value.__cause__ is None

    monkeypatch.setattr("httpx.Client", _make_client_factory(_status_500))
    with pytest.raises(StructuredOutputError) as retry_exc:
        generate_structured_with_retry(
            GeminiLLMProvider(api_key=secret), "hi", TAILORING_SELECTION_SCHEMA, max_retries=0
        )
    assert secret not in str(retry_exc.value)
