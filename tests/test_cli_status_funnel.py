"""Offline CLI status, funnel, and corrupt-DB regression tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from job_radar.db import connect, upsert_job
from job_radar.filters import make_dedup_hash

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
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
