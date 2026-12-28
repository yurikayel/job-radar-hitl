"""Offline CLI smoke tests and deterministic benchmark quality-gate tests."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from job_radar import radar_vagas
from job_radar.db import connect, upsert_job
from job_radar.filters import make_dedup_hash

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EVALS_DIR = REPO_ROOT / "evals"
EXAMPLE_PROFILE = REPO_ROOT / "examples" / "profile.example.yaml"
EXAMPLE_SEED = REPO_ROOT / "examples" / "seed_companies.example.yaml"


def _offline_env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}{os.pathsep}{existing_py}" if existing_py else str(SRC_DIR)
    env["JOB_RADAR_DATA_DIR"] = str(tmp_path / "data")
    env["JOB_RADAR_SEED_FILE"] = str(EXAMPLE_SEED)
    env["JOB_RADAR_PROFILE"] = str(EXAMPLE_PROFILE)
    env["JOB_RADAR_LLM_PROVIDER"] = "offline"
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "DISCORD_WEBHOOK_URL"):
        env.pop(key, None)
    return env


def _run_cli(args: list[str], tmp_path: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "job_radar.radar_vagas", *args]
    return subprocess.run(cmd, cwd=str(tmp_path), env=env, text=True, capture_output=True, check=False)


def _seed_sample_job(db_path: Path) -> int:
    with connect(db_path) as conn:
        job_id, _ = upsert_job(
            conn,
            {
                "company": "Acme FinTech",
                "dedup_hash": make_dedup_hash("Acme FinTech", "Senior Android Engineer — Payments SDK"),
                "title": "Senior Android Engineer — Payments SDK",
                "apply_url": "https://acme-fintech.example.com/jobs/101",
                "source_channel": "direct_ats",
                "geo_bucket": "INTL_ELIGIBLE",
                "fit_score": 88,
                "keyword_overlap_pct": 52.0,
                "hard_blockers": [],
                "jd_raw": "Kotlin Jetpack Compose StateFlow Room Android Keystore payments SDK B2B remote UTC-3",
            },
        )
    return job_id


def test_cli_init_status_funnel_eval_trace_smoke(tmp_path: Path) -> None:
    """Offline CLI subcommands init, status, funnel, eval, and trace exit 0 inside tmp_path."""
    env = _offline_env(tmp_path)
    init_res = _run_cli(["init"], tmp_path, env)
    assert init_res.returncode == 0, init_res.stderr
    assert "Companies=6" in init_res.stdout
    assert (tmp_path / "data" / "jobs.db").exists()

    status_res = _run_cli(["status"], tmp_path, env)
    assert status_res.returncode == 0, status_res.stderr
    assert "Companies: 6 | Jobs: 0 | Applications: 0" in status_res.stdout

    funnel_res = _run_cli(["funnel"], tmp_path, env)
    assert funnel_res.returncode == 0, funnel_res.stderr
    assert "=== Weekly Funnel ===" in funnel_res.stdout

    eval_json = tmp_path / "eval_report.json"
    eval_md = tmp_path / "eval_report.md"
    eval_trace = tmp_path / "eval_trace.jsonl"
    eval_res = _run_cli(
        ["eval", "--markdown-out", str(eval_md), "--json-out", str(eval_json), "--trace-out", str(eval_trace)],
        tmp_path,
        env,
    )
    assert eval_res.returncode == 0, eval_res.stderr
    report = json.loads(eval_json.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert eval_md.exists() and eval_trace.exists()

    trace_json = tmp_path / "trace_summary.json"
    trace_res = _run_cli(["trace", str(eval_trace), "--json-out", str(trace_json)], tmp_path, env)
    assert trace_res.returncode == 0, trace_res.stderr
    summary = json.loads(trace_json.read_text(encoding="utf-8"))
    assert summary["total_spans"] == 5
    assert "fact_audit" in summary["stages"]


def test_cli_outreach_dossier_track_and_tailor_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline job artifact commands write only inside tmp_path and update SQLite CRM state."""
    env = _offline_env(tmp_path)
    assert _run_cli(["init"], tmp_path, env).returncode == 0
    db_path = tmp_path / "data" / "jobs.db"
    job_id = _seed_sample_job(db_path)

    outreach_res = _run_cli(["outreach", str(job_id), "--profile", str(EXAMPLE_PROFILE)], tmp_path, env)
    assert outreach_res.returncode == 0, outreach_res.stderr
    assert "Outreach generated at:" in outreach_res.stdout
    assert list((tmp_path / "data" / "applications").rglob("outreach_*.md"))

    dossier_res = _run_cli(["dossier", str(job_id), "--profile", str(EXAMPLE_PROFILE)], tmp_path, env)
    assert dossier_res.returncode == 0, dossier_res.stderr
    assert "Dossier generated at:" in dossier_res.stdout
    assert list((tmp_path / "data" / "applications").rglob("dossier_*.md"))

    track_res = _run_cli(
        ["track", str(job_id), "--stage", "APPLIED", "--channel", "ATS_DIRECT", "--comp", "USD 120k"],
        tmp_path,
        env,
    )
    assert track_res.returncode == 0, track_res.stderr
    assert "Application ID updated:" in track_res.stdout
    with sqlite3.connect(str(db_path)) as conn:
        assert conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()[0] == "APPLIED"

    monkeypatch.setenv("JOB_RADAR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr("job_radar.tailor.render_pdf_one_page", lambda h, p: (p.write_bytes(b"%PDF-mock"), 1)[1])
    trace_out = tmp_path / "tailor_trace.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        ["job-radar", "tailor", str(job_id), "--profile", str(EXAMPLE_PROFILE), "--trace-out", str(trace_out)],
    )
    radar_vagas.main()
    assert trace_out.exists()
    assert list((tmp_path / "data" / "applications").rglob("cv_*.html"))


def test_installed_console_entrypoint_smoke(tmp_path: Path) -> None:
    """When job-radar console script is installed (e.g. in CI), verify it executes cleanly offline."""
    exe = shutil.which("job-radar")
    if not exe:
        pytest.skip("job-radar console script not installed on PATH in this environment")
    env = _offline_env(tmp_path)
    res = subprocess.run([exe, "init"], cwd=str(tmp_path), env=env, text=True, capture_output=True, check=False)
    assert res.returncode == 0, res.stderr
    assert "Companies=6" in res.stdout


def test_benchmark_deterministic_check_passes_and_catches_regressions(tmp_path: Path) -> None:
    """evals/benchmark.py --check enforces deterministic quality invariants without wall-clock checks."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    import benchmark as bench

    trace_path = tmp_path / "bench_traces.jsonl"
    res = subprocess.run(
        [
            sys.executable,
            str(EVALS_DIR / "benchmark.py"),
            "--iterations",
            "2",
            "--check",
            "--traces-out",
            str(trace_path),
        ],
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "Deterministic Benchmark Gate: PASS" in res.stdout
    spans = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert bench.check_benchmark_gates(spans, 2, 100, 50) == []

    bad_spans: list[dict[str, Any]] = [
        {"name": "retrieve", "status": "ok", "attrs": {"chunks_returned": 1, "top_source_id": "wrong:id"}},
        {"name": "llm_select", "status": "ok", "attrs": {"attempts": 2, "selected_count": 0}},
        {"name": "grounding_audit", "status": "ok", "attrs": {"findings_count": 1}},
        {"name": "pdf_render", "status": "ok", "attrs": {"html_bytes": 0}},
    ]
    violations = bench.check_benchmark_gates(bad_spans, 1, 0, 0)
    assert len(violations) >= 5


def test_cli_doctor_healthy_read_only_and_no_secret_leak(tmp_path: Path) -> None:
    """job-radar doctor exits 0, avoids creating files, and strictly redacts env secrets."""
    env = _offline_env(tmp_path)
    secret_val = "dummy-secret-value-do-not-leak-987654"
    env["OPENAI_API_KEY"] = secret_val
    env["DISCORD_WEBHOOK_URL"] = "https://example.com/hook-secret-token-xyz"

    before_init = _run_cli(["doctor"], tmp_path, env)
    assert before_init.returncode == 0, before_init.stdout + before_init.stderr
    assert "Result: PASS" in before_init.stdout
    assert "not initialized yet" in before_init.stdout
    assert not (tmp_path / "data").exists()
    assert "env:OPENAI_API_KEY" in before_init.stdout and ": set" in before_init.stdout
    assert "env:GEMINI_API_KEY" in before_init.stdout and ": unset" in before_init.stdout
    assert secret_val not in before_init.stdout + before_init.stderr
    assert "dummy-secret" not in before_init.stdout + before_init.stderr
    assert "hook-secret-token-xyz" not in before_init.stdout + before_init.stderr

    assert _run_cli(["init"], tmp_path, env).returncode == 0
    after_init = _run_cli(["doctor"], tmp_path, env)
    assert after_init.returncode == 0, after_init.stdout + after_init.stderr
    assert "7/7 schema tables present" in after_init.stdout
    assert secret_val not in after_init.stdout


def test_cli_doctor_fails_on_missing_or_invalid_profile(tmp_path: Path) -> None:
    """job-radar doctor exits non-zero when required profile YAML is missing or malformed."""
    env = _offline_env(tmp_path)
    missing_profile = tmp_path / "does_not_exist.yaml"
    res_missing = _run_cli(["doctor", "--profile", str(missing_profile)], tmp_path, env)
    assert res_missing.returncode == 1
    assert "Result: FAIL" in res_missing.stdout
    assert "missing" in res_missing.stdout

    bad_profile = tmp_path / "bad_profile.yaml"
    bad_profile.write_text("- not-a-mapping\n", encoding="utf-8")
    res_bad_type = _run_cli(["doctor", "--profile", str(bad_profile)], tmp_path, env)
    assert res_bad_type.returncode == 1
    assert "not a YAML mapping" in res_bad_type.stdout

    corrupt_profile = tmp_path / "corrupt.yaml"
    corrupt_profile.write_text("identity: [unterminated\n", encoding="utf-8")
    res_corrupt = _run_cli(["doctor", "--profile", str(corrupt_profile)], tmp_path, env)
    assert res_corrupt.returncode == 1
    assert "invalid (ScannerError)" in res_corrupt.stdout or "invalid (ParserError)" in res_corrupt.stdout
    assert not (tmp_path / "data").exists()


def test_cli_doctor_fails_on_corrupt_sqlite_and_seed_yaml(tmp_path: Path) -> None:
    """job-radar doctor fails cleanly on corrupt SQLite DB and missing/invalid seed YAML."""
    env = _offline_env(tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "jobs.db").write_bytes(b"not a valid sqlite database")
    res_db = _run_cli(["doctor"], tmp_path, env)
    assert res_db.returncode == 1
    assert "Result: FAIL" in res_db.stdout
    assert "unreadable DB (DatabaseError)" in res_db.stdout

    missing_seed = tmp_path / "missing_seed.yaml"
    res_missing = _run_cli(["doctor", "--seed", str(missing_seed)], tmp_path, env)
    assert res_missing.returncode == 1
    assert "missing_seed.yaml missing" in res_missing.stdout

    bad_type_seed = tmp_path / "list_seed.yaml"
    bad_type_seed.write_text("- item\n", encoding="utf-8")
    assert "not a YAML mapping" in _run_cli(["doctor", "--seed", str(bad_type_seed)], tmp_path, env).stdout

    no_list_seed = tmp_path / "nolist_seed.yaml"
    no_list_seed.write_text("companies: wrong\n", encoding="utf-8")
    res_no_list = _run_cli(["doctor", "--seed", str(no_list_seed)], tmp_path, env)
    assert res_no_list.returncode == 1
    assert "missing 'companies' list" in res_no_list.stdout

    corrupt_seed = tmp_path / "corrupt_seed.yaml"
    corrupt_seed.write_text("companies: [unterminated\n", encoding="utf-8")
    res_corrupt = _run_cli(["doctor", "--seed", str(corrupt_seed)], tmp_path, env)
    assert res_corrupt.returncode == 1
    assert "invalid (ScannerError)" in res_corrupt.stdout or "invalid (ParserError)" in res_corrupt.stdout


def test_cli_scan_dry_run_reports_fetch_diagnostics_without_writes_or_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """scan --dry-run prints FetchReport summary, redacts secrets, writes zero DB/digest, and sends zero alerts."""
    from job_radar.fetchers import FetchReport, FetchResult

    secret = "DRY_RUN_SECRET_TOKEN"
    monkeypatch.setenv("JOB_RADAR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JOB_RADAR_SEED_FILE", str(EXAMPLE_SEED))
    monkeypatch.setenv("JOB_RADAR_PROFILE", str(EXAMPLE_PROFILE))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", secret)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "12345")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", f"https://example.com/hook?key={secret}")

    good_job = {
        "company": "Acme FinTech",
        "external_job_id": "101",
        "title": "Senior Android Engineer",
        "location": "LATAM Remote",
        "is_remote": True,
        "apply_url": "https://acme.example.com/jobs/101",
        "source_channel": "direct_ats",
        "posted_at": "2026-01-01",
        "jd_raw": "Kotlin Android Jetpack Compose Coroutines SDK Payments KMP JUnit CI/CD B2B",
    }
    noise_job = {
        "company": "Acme FinTech",
        "external_job_id": "102",
        "title": "Account Executive",
        "location": "Remote",
        "is_remote": True,
        "apply_url": "https://acme.example.com/jobs/102",
        "source_channel": "direct_ats",
        "posted_at": "2026-01-01",
        "jd_raw": "Enterprise sales quota",
    }
    report = FetchReport(
        jobs=[good_job, noise_job],
        results=[
            FetchResult(source="greenhouse:acme-fintech-demo", jobs=[good_job, noise_job]),
            FetchResult(
                source="lever:cobalt-payments-demo",
                error=f"HTTP 429?key={secret}",
                error_kind="rate_limited",
                status_code=429,
            ),
            FetchResult(
                source="inhire:demo",
                error="Unsupported ATS provider 'inhire'",
                error_kind="unsupported_provider",
            ),
        ],
    )

    async def _fake_fetch(companies: list[dict[str, Any]]) -> FetchReport:
        assert len(companies) == 6
        return report

    def _forbid_alerts(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Alerts must not be sent during scan --dry-run")

    monkeypatch.setattr(radar_vagas, "fetch_all_sources_report", _fake_fetch)
    monkeypatch.setattr(radar_vagas, "_send_alerts", _forbid_alerts)
    monkeypatch.setattr(sys, "argv", ["job-radar", "scan", "--min-score", "55", "--dry-run"])
    radar_vagas.main()
    out = capsys.readouterr().out
    assert not (tmp_path / "data").exists()
    assert "dry-run" in out
    assert "[OK  ] greenhouse:acme-fintech-demo: fetched=2" in out
    assert "rate_limited" in out and "unsupported_provider" in out
    assert "Summary: fetched=2 | eligible=1 | high_fit=1 | errors=2 | min_score=55" in out
    assert secret not in out


def test_send_alerts_redacts_telegram_and_discord_tokens(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Mocked Telegram and Discord failures log redacted paths and never leak synthetic tokens."""
    import httpx

    tg_token = "999888:SYNTH_TG_TOKEN"
    dc_token = "SYNTH_DISCORD_WEBHOOK_TOKEN"
    discord_url = f"https://discord.com/api/webhooks/123456/{dc_token}"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", tg_token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", discord_url)
    real_client = httpx.Client

    def _fail_handler(request: httpx.Request) -> httpx.Response:
        if "telegram" in str(request.url):
            return httpx.Response(401, text=f"unauthorized {request.url}", request=request)
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    transport = httpx.MockTransport(_fail_handler)
    monkeypatch.setattr("httpx.Client", lambda *args, **kwargs: real_client(transport=transport))
    job = {
        "fit_score": 88,
        "company": "Acme FinTech",
        "title": "Senior Android Engineer",
        "geo_bucket": "INTL_ELIGIBLE",
        "apply_url": "https://example.com/jobs/1",
    }
    with caplog.at_level("WARNING"):
        radar_vagas._send_alerts([job])
    assert tg_token not in caplog.text
    assert dc_token not in caplog.text
    assert "/bot[REDACTED]/sendMessage" in caplog.text
    assert "/api/webhooks/123456/[REDACTED]" in caplog.text


def test_cli_doctor_json_output_is_valid_redacted_and_deterministic(tmp_path: Path) -> None:
    """job-radar doctor --json emits valid, deterministic, redacted JSON with zero absolute paths."""
    env = _offline_env(tmp_path)
    secret = "DOCTOR_JSON_SECRET_TOKEN"
    env["TELEGRAM_BOT_TOKEN"] = secret
    env["DISCORD_WEBHOOK_URL"] = f"https://discord.com/api/webhooks/1/{secret}"
    res_ok = _run_cli(["doctor", "--json"], tmp_path, env)
    assert res_ok.returncode == 0, res_ok.stderr
    payload = json.loads(res_ok.stdout)
    assert payload["mode"] == "read_only" and payload["passed"] is True and payload["result"] == "PASS"
    assert res_ok.stdout.strip() == json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    assert secret not in res_ok.stdout and str(tmp_path) not in res_ok.stdout
    checks = {item["name"]: item for item in payload["checks"]}
    assert checks["env:TELEGRAM_BOT_TOKEN"]["detail"] == "set"
    assert checks["env:OPENAI_API_KEY"]["detail"] == "unset"
    assert not (tmp_path / "data").exists()

    missing = tmp_path / "missing_profile.yaml"
    res_fail = _run_cli(["doctor", "--profile", str(missing), "--json"], tmp_path, env)
    assert res_fail.returncode == 1
    fail_payload = json.loads(res_fail.stdout)
    assert fail_payload["passed"] is False and fail_payload["result"] == "FAIL"
    assert str(tmp_path) not in res_fail.stdout


def test_cli_scan_dry_run_json_output_and_flag_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """scan --dry-run --json emits deterministic redacted JSON; scan --json without --dry-run fails."""
    from job_radar.fetchers import FetchReport, FetchResult

    secret = "SCAN_JSON_SECRET_TOKEN"
    monkeypatch.setenv("JOB_RADAR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("JOB_RADAR_SEED_FILE", str(EXAMPLE_SEED))
    monkeypatch.setenv("JOB_RADAR_PROFILE", str(EXAMPLE_PROFILE))
    report = FetchReport(
        jobs=[
            {
                "company": "Acme FinTech",
                "external_job_id": "101",
                "title": "Senior Android Engineer",
                "location": "LATAM Remote",
                "is_remote": True,
                "apply_url": "https://example.com/jobs/101",
                "source_channel": "direct_ats",
                "posted_at": "2026-01-01",
                "jd_raw": "Kotlin Android Jetpack Compose Coroutines SDK Payments KMP JUnit CI/CD B2B",
            }
        ],
        results=[
            FetchResult(
                source="lever:demo",
                error=f"POST https://api.telegram.org/bot99:{secret}/sendMessage failed",
                error_kind="transport_error",
            )
        ],
    )

    async def _fake_fetch(companies: list[dict[str, Any]]) -> FetchReport:
        return report

    monkeypatch.setattr(radar_vagas, "fetch_all_sources_report", _fake_fetch)
    monkeypatch.setattr(sys, "argv", ["job-radar", "scan", "--min-score", "55", "--dry-run", "--json"])
    radar_vagas.main()
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["dry_run"] is True and payload["mode"] == "read_only"
    assert payload["summary"] == {"eligible": 1, "errors": 1, "fetched": 1, "high_fit": 1, "min_score": 55}
    assert out.strip() == json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    assert secret not in out and "/bot[REDACTED]/sendMessage" in out and str(tmp_path) not in out
    assert not (tmp_path / "data").exists()

    monkeypatch.setattr(sys, "argv", ["job-radar", "scan", "--json"])
    with pytest.raises(SystemExit) as exc_info:
        radar_vagas.main()
    assert exc_info.value.code == 2


def test_cli_status_and_funnel_json_on_uninitialized_db(tmp_path: Path) -> None:
    """status --json and funnel --json fail cleanly without creating files on an uninitialized DB."""
    env = _offline_env(tmp_path)
    for subcmd in ("status", "funnel"):
        res = _run_cli([subcmd, "--json"], tmp_path, env)
        assert res.returncode == 1
        payload = json.loads(res.stdout)
        assert payload["initialized"] is False and payload["mode"] == "read_only"
        assert "database not initialized" in payload["error"]
        assert str(tmp_path) not in res.stdout
        assert res.stdout.strip() == json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    assert not (tmp_path / "data").exists()


def test_cli_status_and_funnel_json_on_initialized_db(tmp_path: Path) -> None:
    """status --json and funnel --json emit deterministic, redacted JSON matching CRM counts."""
    env = _offline_env(tmp_path)
    assert _run_cli(["init"], tmp_path, env).returncode == 0
    db_path = tmp_path / "data" / "jobs.db"
    job_id = _seed_sample_job(db_path)
    secret = "STATUS_JSON_SECRET_TOKEN"
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE jobs SET title = ? WHERE id = ?",
            (f"Android Lead ?key={secret}", job_id),
        )
        conn.commit()
    assert (
        _run_cli(["track", str(job_id), "--stage", "APPLIED", "--channel", "ATS_DIRECT"], tmp_path, env).returncode == 0
    )

    status_res = _run_cli(["status", "--json"], tmp_path, env)
    assert status_res.returncode == 0, status_res.stderr
    status_data = json.loads(status_res.stdout)
    assert status_res.stdout.strip() == json.dumps(status_data, indent=2, sort_keys=True, ensure_ascii=False)
    assert status_data["mode"] == "read_only"
    assert (status_data["companies"], status_data["jobs_total"], status_data["applications"]) == (6, 1, 1)
    assert status_data["by_status"] == {"APPLIED": 1} and status_data["by_geo"] == {"INTL_ELIGIBLE": 1}
    assert len(status_data["top_jobs"]) == 1
    assert secret not in status_res.stdout and "[REDACTED]" in status_data["top_jobs"][0]["title"]
    assert str(tmp_path) not in status_res.stdout

    funnel_res = _run_cli(["funnel", "--json"], tmp_path, env)
    assert funnel_res.returncode == 0, funnel_res.stderr
    funnel_data = json.loads(funnel_res.stdout)
    assert funnel_res.stdout.strip() == json.dumps(funnel_data, indent=2, sort_keys=True, ensure_ascii=False)
    assert funnel_data["mode"] == "read_only" and funnel_data["apps_7d_by_channel"] == {"ATS_DIRECT": 1}
    assert funnel_data["apps_by_stage"] == {"APPLIED": 1} and funnel_data["queue"] == 0
    assert funnel_data["outbound_7d"] == 0 and funnel_data["outreach_7d"] == 0 and funnel_data["resumes_built"] == 0
    assert funnel_data["weekly_targets"] == {"ATS_DIRECT": 12, "OUTBOUND": 10, "REFERRAL": 2}
    assert str(tmp_path) not in funnel_res.stdout


@pytest.mark.parametrize("subcmd", ["status", "funnel"])
def test_cli_status_and_funnel_corrupt_sqlite_db(tmp_path: Path, subcmd: str) -> None:
    """status and funnel exit 1 cleanly on corrupt jobs.db in both human and --json modes."""
    env = _offline_env(tmp_path)
    secret = "CORRUPT_DB_SECRET_TOKEN"
    env["TELEGRAM_BOT_TOKEN"] = secret
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "jobs.db").write_bytes(b"corrupt non-sqlite bytes " + secret.encode("utf-8"))

    human = _run_cli([subcmd], tmp_path, env)
    assert human.returncode == 1
    assert "Traceback" not in human.stdout + human.stderr
    assert "database unavailable (DatabaseError)" in human.stderr
    assert secret not in human.stdout + human.stderr
    assert str(tmp_path) not in human.stdout + human.stderr

    as_json = _run_cli([subcmd, "--json"], tmp_path, env)
    assert as_json.returncode == 1
    assert "Traceback" not in as_json.stderr
    payload = json.loads(as_json.stdout)
    assert payload == {"error": "database unavailable (DatabaseError)", "initialized": False, "mode": "read_only"}
    assert as_json.stdout.strip() == json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)
    assert secret not in as_json.stdout + as_json.stderr
    assert str(tmp_path) not in as_json.stdout + as_json.stderr
