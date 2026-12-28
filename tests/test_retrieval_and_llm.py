"""Tests for hybrid RAG retrieval, pluggable LLM structured output, grounding, and page enforcement."""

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
    detect_role_drift,
    detect_scope_inflation,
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
    expand_cross_lingual_query,
)
from job_radar.tailor import build_tailored_html_with_citations, load_profile, tailor_for_job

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


def test_chunk_profile_excludes_metrics_todo_and_keeps_stable_ids() -> None:
    """Chunks have stable source_ids and never index unverified metrics_todo entries."""
    profile = load_profile(EXAMPLE_PROFILE)
    profile["metrics_todo"] = ["SECRET_DRAFT_999%"]
    chunks = chunk_profile(profile, lang="en")
    ids = {c.source_id for c in chunks}
    assert "exp:acme_fintech:acme_sdk_mod" in ids
    assert "exp:cobalt_payments:cobalt_security" in ids
    assert "project:app:acme_pay" in ids
    assert "skill:android_core" in ids
    assert all("SECRET_DRAFT_999%" not in c.text for c in chunks)


def test_hybrid_retriever_returns_bm25_vector_and_rrf_scores() -> None:
    """HybridRetriever ranks relevant chunks with literal snippets and all three scores."""
    profile = load_profile(EXAMPLE_PROFILE)
    retriever = HybridRetriever.from_profile(profile, lang="en")
    results = retriever.retrieve(
        "Android Keystore certificate pinning R8 ProGuard", top_k=3, kind_filter="experience_bullet"
    )
    assert len(results) == 3
    top = results[0]
    assert top.source_id == "exp:cobalt_payments:cobalt_security"
    assert top.bm25_score > 0.0
    assert top.vector_score > 0.0
    assert top.hybrid_score > 0.0
    assert "Android Keystore" in top.text


def test_api_embedding_providers_require_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Optional API embedding adapters fail clearly when API keys are unset."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider(api_key="").embed_texts(["hello"])
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiEmbeddingProvider(api_key="").embed_texts(["hello"])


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


def test_scope_inflation_guard_blocks_unbacked_ownership_claims() -> None:
    """Inflated verbs fail against weaker cited/company text without penalizing supported claims."""
    profile = load_profile(EXAMPLE_PROFILE)
    chunks = {c.source_id: c.text for c in chunk_profile(profile, lang="en")}

    assert detect_scope_inflation("Architected checkout modules.", ["Contributed to checkout modules."])
    assert detect_scope_inflation("Owned end-to-end payment SDK.", ["Assisted with payment SDK maintenance."])
    assert detect_scope_inflation("Founded the wallet platform.", ["Architected modular wallet SDKs."])
    assert detect_scope_inflation("Arquitetou o fluxo REST.", ["Manteve modulos REST de checkout."])
    assert detect_scope_inflation("Architected modular Kotlin SDKs.", ["Architected modular Kotlin SDKs."]) == []

    cited_fail = audit_cited_claim(
        "Architected high-reliability REST synchronization modules.",
        ["exp:cobalt_payments:cobalt_testing"],
        chunks,
        profile,
    )
    assert any(item.startswith("scope_inflation:") for item in cited_fail)
    company_fail = audit_company_attribution(
        [{"company": "Northstar Mobile", "text": "Founded the offline-first wallet initiative."}],
        profile,
    )
    assert any(item.startswith("scope_inflation:") for item in company_fail)


def test_pt_br_spelled_numbers_caught_without_false_positives() -> None:
    """PT-BR spelled quantities/multipliers are flagged while verified PT-BR prose stays clean."""
    profile = load_profile(EXAMPLE_PROFILE)
    adversarial = [
        "Liderou quarenta engenheiros em times de pagamento.",
        "Atendeu cinco milhões de usuários ativos.",
        "Acelerou o build três vezes com cache.",
        "Dobrou a cobertura de testes em produção.",
        "Reduziu pela metade o tempo de inicialização.",
    ]
    for sentence in adversarial:
        assert audit_resume_facts(sentence, profile), f"Expected flag for: {sentence}"

    legit_pt = "Manteve módulos REST e caches SQLite de alta confiabilidade para fluxos de checkout presencial."
    assert audit_company_attribution([{"company": "Cobalt Payments", "text": legit_pt}], profile) == []
    assert audit_resume_facts(legit_pt, profile) == []


def test_cross_lingual_retrieval_pt_en_synonyms() -> None:
    """PT<->EN synonym expansion enables cross-lingual retrieval across EN and PT corpora."""
    expanded = expand_cross_lingual_query("carteira offline-first banco de dados concorrencia")
    for term in ("wallet", "database", "sqlite", "concurrency", "coroutines"):
        assert term in expanded.split()

    profile = load_profile(EXAMPLE_PROFILE)
    en_retriever = HybridRetriever.from_profile(profile, lang="en")
    pt_query_hits = en_retriever.retrieve(
        "carteira offline-first banco de dados", top_k=3, kind_filter="experience_bullet"
    )
    assert pt_query_hits[0].source_id == "exp:northstar_mobile:northstar_wallet"

    pt_retriever = HybridRetriever.from_profile(profile, lang="pt")
    en_wallet_hits = pt_retriever.retrieve("offline wallet", top_k=3, kind_filter="experience_bullet")
    assert en_wallet_hits[0].source_id == "exp:northstar_mobile:northstar_wallet"
    en_db_hits = pt_retriever.retrieve("wallet database", top_k=3, kind_filter="experience_bullet")
    en_db_ids = {item.source_id for item in en_db_hits}
    assert "exp:northstar_mobile:northstar_wallet" in en_db_ids
    assert "exp:cobalt_payments:cobalt_testing" in en_db_ids


def test_cli_eval_subcommand_writes_versioned_json(tmp_path: Path) -> None:
    """job-radar eval runs deterministic suite and emits dataset_version + sha256 JSON + trace JSONL."""
    import json

    from job_radar.radar_vagas import cmd_eval
    from job_radar.telemetry import load_spans_jsonl

    json_out = tmp_path / "eval_report.json"
    md_out = tmp_path / "eval_report.md"
    trace_out = tmp_path / "eval_trace.jsonl"
    rc = cmd_eval(markdown_out=str(md_out), json_out=str(json_out), trace_out=str(trace_out))
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["dataset_version"] == "2.2.0"
    assert len(payload["dataset_sha256"]) == 64
    assert payload["fact_audit"]["total"] >= 104
    assert payload["contract_modality"]["accuracy"] == 1.0
    assert f"`{payload['dataset_version']}`" in md_out.read_text(encoding="utf-8")
    spans = load_spans_jsonl(trace_out)
    assert [s["name"] for s in spans] == [
        "fact_audit",
        "geo_classification",
        "overlap_window",
        "hybrid_retrieval",
        "contract_detection",
    ]


def test_tailor_for_job_traced_exports_jsonl_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """tailor_for_job_traced exports retrieve, grounding_audit, and pdf_render spans."""
    from job_radar.tailor import tailor_for_job_traced
    from job_radar.telemetry import load_spans_jsonl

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
    from job_radar.tailor import tailor_for_job_traced
    from job_radar.telemetry import load_spans_jsonl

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


def test_role_and_years_drift_guard_en_and_pt() -> None:
    """Role/seniority inflation and decade drift fail without flagging verified titles."""
    profile = load_profile(EXAMPLE_PROFILE)
    chunks = {c.source_id: c.text for c in chunk_profile(profile, lang="en")}

    assert any(t.startswith("role_drift:vp") for t in detect_role_drift("VP of Engineering", ["Android Engineer"]))
    assert any(t.startswith("role_drift:cto") for t in detect_role_drift("Acted as CTO", ["Software Developer"]))
    assert any(t.startswith("role_drift:staff") for t in detect_role_drift("Staff Engineer", ["Senior Engineer"]))
    assert any(
        t.startswith("role_drift:diretor") for t in detect_role_drift("Diretor de Engenharia", ["Engenheiro Android"])
    )
    assert any(
        t.startswith("role_drift:senior") for t in detect_role_drift("Senior Android Engineer", ["Android Engineer"])
    )
    assert any(
        t.startswith("years_drift:")
        for t in detect_role_drift("Over a decade of Android experience", ["9 years building apps"])
    )
    assert any(
        t.startswith("years_drift:")
        for t in detect_role_drift("Mais de uma década em mobile", ["9 anos em aplicativos Android"])
    )
    assert detect_role_drift("Over a decade of Android experience", ["12 years building apps"]) == []
    assert detect_role_drift("Senior Android Engineer", ["Senior Android Engineer"]) == []

    cited_fail = audit_cited_claim(
        "Staff Android Engineer shipping Kotlin SDKs with 10M+ downloads.",
        ["exp:acme_fintech:acme_sdk_mod"],
        chunks,
        profile,
    )
    assert any(item.startswith("role_drift:staff") for item in cited_fail)
    cobalt_fail = audit_company_attribution(
        [{"company": "Cobalt Payments", "text": "Senior Android Engineer securing payments."}],
        profile,
    )
    assert any(item.startswith("role_drift:senior") for item in cobalt_fail)


def test_render_report_html_is_offline_and_escaped() -> None:
    """HTML dashboard contains key metrics, SHA-256, zero external assets, and escapes HTML."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "evals"))
    from render_report_html import collect_dashboard_summary, render_dashboard_html

    summary = collect_dashboard_summary()
    rendered = render_dashboard_html(summary)
    assert "<script" not in rendered.lower()
    assert "http://" not in rendered.lower() and "https://" not in rendered.lower()
    assert summary["dataset_sha256"] in rendered
    assert "Precision" in rendered and "Recall" in rendered and "F1 Score" in rendered and "FPR" in rendered
    assert "TP:" in rendered and "FP:" in rendered and "TN:" in rendered and "FN:" in rendered
    assert "adversarial_role_drift" in rendered

    summary["dataset_version"] = '<script>alert("xss")</script>'
    escaped = render_dashboard_html(summary)
    assert '<script>alert("xss")</script>' not in escaped
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in escaped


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
