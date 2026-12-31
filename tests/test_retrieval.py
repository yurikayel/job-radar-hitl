"""Tests for hybrid RAG retrieval, cross-lingual ranking, grounding guards, and eval reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from job_radar.grounding import (
    audit_cited_claim,
    audit_company_attribution,
    audit_resume_facts,
    detect_role_drift,
    detect_scope_inflation,
)
from job_radar.radar_vagas import cmd_eval
from job_radar.retrieval import (
    GeminiEmbeddingProvider,
    HybridRetriever,
    OpenAIEmbeddingProvider,
    chunk_profile,
    expand_cross_lingual_query,
)
from job_radar.tailor import load_profile
from job_radar.telemetry import load_spans_jsonl

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PROFILE = REPO_ROOT / "examples" / "profile.example.yaml"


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
    json_out = tmp_path / "eval_report.json"
    md_out = tmp_path / "eval_report.md"
    trace_out = tmp_path / "eval_trace.jsonl"
    rc = cmd_eval(markdown_out=str(md_out), json_out=str(json_out), trace_out=str(trace_out))
    assert rc == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["passed"] is True
    assert payload["dataset_version"] == "2.3.0"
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
