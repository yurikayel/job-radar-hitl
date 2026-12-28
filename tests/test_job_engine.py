"""Unit tests for filters, fictional profile, tailor audit, outreach, dossier, and SQLite CRM."""

from __future__ import annotations

from pathlib import Path

import pytest

from job_radar.db import (
    connect,
    get_funnel_summary,
    get_top_jobs,
    get_weekly_funnel_metrics,
    init_db,
    seed_applications,
    seed_companies,
    track_application,
    upsert_job,
)
from job_radar.dossier import generate_interview_dossier
from job_radar.filters import (
    classify_geo_eligibility,
    detect_contract_and_modality,
    detect_hard_blockers,
    evaluate_job,
    is_overlap_in_target_window,
    make_dedup_hash,
    sanitize_http_url,
    score_job_deterministic,
)
from job_radar.outreach import build_outreach_sequence, generate_outreach_pack
from job_radar.tailor import audit_resume_facts, build_tailored_html, load_profile

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = REPO_ROOT / "src" / "job_radar"
EXAMPLE_PROFILE = REPO_ROOT / "examples" / "profile.example.yaml"
EXAMPLE_SEED = REPO_ROOT / "examples" / "seed_companies.example.yaml"


def test_make_dedup_hash_normalizes_bracket_ids_and_geo() -> None:
    """Equivalent company/title variants map to the same dedup hash."""
    h1 = make_dedup_hash("Acme Corp", "[Job - 32986] Senior Android Developer (AI Driven), Brazil")
    h2 = make_dedup_hash("Acme Corp", "Senior Android Developer (AI Driven)")
    h3 = make_dedup_hash("Stripe", "Senior Android Software Engineer")
    assert h1 == h2
    assert h1 != h3


def test_classify_geo_eligibility_and_noise_rejection() -> None:
    """Reject non-Android titles and US-only locations without LATAM/Brazil."""
    assert (
        classify_geo_eligibility("Brazil", "C# MAUI cross-platform", True, "Software Engineer (MAUI)")
        == "IRRELEVANT_STACK"
    )
    assert (
        classify_geo_eligibility("Worldwide", "Python ML models", True, "Staff Machine Learning Engineer")
        == "IRRELEVANT_STACK"
    )
    assert classify_geo_eligibility("Remote", "React Web SDK", True, "Web SDK Engineer") == "IRRELEVANT_STACK"
    assert (
        classify_geo_eligibility("Remote, Brazil", "Banco de talentos", True, "[BANCO DE TALENTOS] Engenharia")
        == "IRRELEVANT_STACK"
    )
    assert (
        classify_geo_eligibility("United States (Remote)", "Kotlin Android SDK", True, "Senior Android Engineer")
        == "REJECT_US_EU_ONLY"
    )
    assert (
        classify_geo_eligibility("LATAM", "Remote contractor Kotlin KMP", True, "Lead Mobile Engineer")
        == "INTL_ELIGIBLE"
    )
    assert (
        classify_geo_eligibility("Remote", "Kotlin Jetpack Compose", True, "Senior Android Engineer")
        == "AMBIGUOUS_REMOTE_REVIEW"
    )


def test_detect_hard_blockers_and_scoring() -> None:
    """High-fit Android payments role outscores roles with blockers."""
    good_jd = "Kotlin Android Jetpack Compose Coroutines Flow Clean Architecture SDK Payments KMP JUnit CI/CD"
    good_blockers = detect_hard_blockers("Senior Android Engineer", good_jd, "Brazil Remote")
    good_score, _ = score_job_deterministic("Senior Android Engineer", good_jd, "BR_ELIGIBLE", good_blockers)

    blocked_jd = "Bachelor's degree required. Deep iOS/Swift expertise. Must reside in the US."
    bad_blockers = detect_hard_blockers("Senior Android Backend Engineer", blocked_jd, "Remote - US Only")
    bad_score, _ = score_job_deterministic(
        "Senior Android Backend Engineer", blocked_jd, "REJECT_US_EU_ONLY", bad_blockers
    )

    assert good_blockers == []
    assert good_score >= 80
    assert {"DEGREE_REQUIRED", "IOS_PRIMARY", "BACKEND_ONLY"}.issubset(set(bad_blockers))
    assert bad_score < 40


def test_overlap_target_window_helper() -> None:
    """Verify calibrated keyword overlap target window boundaries (40%-59%)."""
    assert is_overlap_in_target_window(40.0) is True
    assert is_overlap_in_target_window(53.8) is True
    assert is_overlap_in_target_window(59.0) is True
    assert is_overlap_in_target_window(39.9) is False
    assert is_overlap_in_target_window(59.1) is False


def test_example_profile_and_tailor_fact_audit() -> None:
    """Built HTML passes fact audit and fabricated metrics are caught."""
    profile = load_profile(EXAMPLE_PROFILE)
    sample_job = {
        "id": 99,
        "company": "Acme FinTech",
        "title": "Senior Android Developer (AI Driven)",
        "geo_bucket": "BR_ELIGIBLE",
        "jd_raw": "Kotlin Android Jetpack Compose AI-driven architecture and testing.",
    }
    html_text, lang, _, bullet_ids = build_tailored_html(sample_job, profile)
    assert lang == "en"
    assert len(bullet_ids) >= 6
    assert "Alex Rivera" in html_text
    assert audit_resume_facts(html_text, profile) == []

    hallucinated = html_text + "<p>Deployed on 180K+ devices with 99.94% crash-free and 3x speedup</p>"
    caught = audit_resume_facts(hallucinated, profile)
    assert {"180K+", "99.94%", "3x"}.issubset(set(caught))


def test_outreach_dossier_and_sqlite_crm(tmp_path: Path) -> None:
    """Verify SQLite persistence, tracking, outreach pack, and dossier generation."""
    db_file = tmp_path / "test_jobs.db"
    init_db(db_file, PKG_DIR / "schema.sql")
    profile = load_profile(EXAMPLE_PROFILE)

    with connect(db_file) as conn:
        assert seed_companies(conn, EXAMPLE_SEED) >= 5
        assert seed_applications(conn) == 0
        job_id, is_new = upsert_job(
            conn,
            {
                "company": "Northstar Labs",
                "dedup_hash": make_dedup_hash("Northstar Labs", "Senior Android Engineer"),
                "title": "Senior Android Engineer",
                "apply_url": "https://example.com/jobs/senior-android-engineer",
                "source_channel": "himalayas",
                "geo_bucket": "INTL_ELIGIBLE",
                "fit_score": 78,
                "keyword_overlap_pct": 53.8,
                "hard_blockers": [],
                "jd_raw": "Kotlin Android Jetpack Compose KMP GraphQL",
            },
        )
        assert is_new is True
        assert any(r["company"] == "Northstar Labs" for r in get_top_jobs(conn, min_score=70, limit=10))

        seq = build_outreach_sequence(
            {
                "company": "Northstar Labs",
                "title": "Senior Android Engineer",
                "geo_bucket": "INTL_ELIGIBLE",
                "jd_raw": "Kotlin",
            },
            profile,
        )
        assert "http" not in seq["touch1"]
        assert len(seq["touch1"].split()) < 95
        assert "Alex Rivera" not in seq["touch1"]

        out_md = generate_outreach_pack(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE)
        dos_md = generate_interview_dossier(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE)
        assert out_md.exists() and "Hiring Manager" in out_md.read_text(encoding="utf-8")
        assert dos_md.exists() and "GraphQL" in dos_md.read_text(encoding="utf-8")
        assert "Acme FinTech" in dos_md.read_text(encoding="utf-8")

        app_id = track_application(conn, job_id, "RECRUITER_SCREEN", "OUTBOUND_BYPASS", "8000 USD/mo")
        assert app_id > 0
        assert get_weekly_funnel_metrics(conn)["apps_7d_by_channel"].get("OUTBOUND_BYPASS") == 1
        assert get_funnel_summary(conn)["applications"] == 1


def test_contract_and_modality_detector_pt_en() -> None:
    """Detector recognizes CLT/PJ/B2B/EOR, remote/hybrid/onsite, and UTC-3/Brazil overlap."""
    br = detect_contract_and_modality("Android Senior", "Contratacao CLT ou PJ, 100% remoto", "Sao Paulo")
    assert br.to_dict()["is_clt"] is True
    assert br.to_dict()["is_pj"] is True
    assert br.to_dict()["is_remote"] is True
    assert br.to_dict()["is_hybrid"] is False

    intl = evaluate_job("Senior Android Engineer", "Remote B2B or EOR with UTC-3 overlap", "LATAM", True)
    flags = intl.contract_profile.to_dict()
    assert flags["is_b2b"] is True and flags["is_eor"] is True
    assert flags["has_br_overlap"] is True
    assert intl.geo_bucket == "INTL_ELIGIBLE"

    br_overlap = detect_contract_and_modality("Senior Android Engineer", "Remote with Brazil overlap", "LATAM")
    assert br_overlap.overlap_signals == ("BRAZIL_OVERLAP",)

    hybrid = detect_contract_and_modality("Android Engineer", "Modelo hibrido ou presencial, EOR", "Curitiba")
    assert hybrid.work_modes == ("HYBRID", "ONSITE")
    assert hybrid.contract_models == ("EOR",)

    from job_radar.dossier import _format_contract_line

    assert _format_contract_line("Senior Android", "Remote B2B or EOR, UTC-3", "LATAM") == "B2B, EOR · REMOTE · UTC-3"
    assert _format_contract_line("Android Engineer", "Kotlin", "") == "Unspecified"


def test_sanitize_http_url_allows_clean_http_and_rejects_unsafe() -> None:
    """Only clean http/https URLs without control or Markdown-breaking chars pass."""
    assert sanitize_http_url("https://acme.example.com/jobs/101") == "https://acme.example.com/jobs/101"
    assert sanitize_http_url("http://acme.example.com/jobs?id=7&ref=ats#apply") == (
        "http://acme.example.com/jobs?id=7&ref=ats#apply"
    )
    rejected = [
        None,
        "",
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///etc/passwd",
        "file://localhost/etc/passwd",
        "ftp://acme.example.com/jobs/1",
        "https://acme.example.com/job\r\ninjected",
        "https://acme.example.com/job\ninjected",
        "https://acme.example.com/job with space",
        "https://acme.example.com/job](https://evil.example.com)",
        "https://acme.example.com/job(1)",
        "https://acme.example.com/job`cmd`",
        "https://acme.example.com/job<tag>",
        "https://acme.example.com/job\\path",
        "https://user:pass@example.com/jobs/1",
        "https://",
        "https://acme.example.com:99999/jobs/1",
    ]
    for bad in rejected:
        assert sanitize_http_url(bad) == "", f"expected rejection for {bad!r}"


def test_markdown_renderers_sanitize_apply_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Digest, dossier, and outreach never emit unsafe apply_url schemes or Markdown injection."""
    from job_radar import radar_vagas

    db_file = tmp_path / "data" / "jobs.db"
    init_db(db_file, PKG_DIR / "schema.sql")
    evil_url = "https://acme.example.com/ok](https://evil.example.com)"
    with connect(db_file) as conn:
        job_id, _ = upsert_job(
            conn,
            {
                "company": "Acme FinTech",
                "dedup_hash": make_dedup_hash("Acme FinTech", "Senior Android Engineer"),
                "title": "Senior Android Engineer",
                "apply_url": evil_url,
                "source_channel": "direct_ats",
                "geo_bucket": "INTL_ELIGIBLE",
                "fit_score": 90,
                "keyword_overlap_pct": 50.0,
                "hard_blockers": [],
                "jd_raw": "Kotlin Jetpack Compose",
            },
        )
        out_md = generate_outreach_pack(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE)
        dos_md = generate_interview_dossier(conn, job_id, tmp_path / "out", EXAMPLE_PROFILE)
    assert "evil.example.com" not in out_md.read_text(encoding="utf-8")
    assert "evil.example.com" not in dos_md.read_text(encoding="utf-8")
    monkeypatch.setenv("JOB_RADAR_DATA_DIR", str(tmp_path / "data"))
    radar_vagas._write_digest(55)
    digest_text = (tmp_path / "data" / "digest_today.md").read_text(encoding="utf-8")
    assert "evil.example.com" not in digest_text
    assert "| — |" in digest_text
