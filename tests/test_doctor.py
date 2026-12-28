"""Unit tests for read-only doctor edge cases (schema gaps, permissions, formatting)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from job_radar.doctor import (
    CheckResult,
    format_doctor_json,
    format_doctor_report,
    run_doctor_checks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PROFILE = REPO_ROOT / "examples" / "profile.example.yaml"
EXAMPLE_SEED = REPO_ROOT / "examples" / "seed_companies.example.yaml"


def test_doctor_fails_on_partial_sqlite_schema(tmp_path: Path) -> None:
    """Partial SQLite DB with only one table fails with the exact missing table names."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "jobs.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE companies (id INTEGER PRIMARY KEY, name TEXT)")
        conn.commit()
    finally:
        conn.close()

    checks = {c.name: c for c in run_doctor_checks(EXAMPLE_PROFILE, EXAMPLE_SEED, data_dir)}
    db_check = checks["sqlite_db"]
    assert db_check.status == "FAIL" and db_check.required is True
    assert "missing tables:" in db_check.detail
    for table in ("applications", "contacts", "interviews", "jobs", "outreach_touches", "resume_versions"):
        assert table in db_check.detail
    assert "companies" not in db_check.detail
    _, passed = format_doctor_report(list(checks.values()))
    assert passed is False


def test_doctor_fails_on_unwritable_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unwritable data_dir or unwritable parent reports FAIL deterministically across OSes."""
    existing_dir = tmp_path / "data"
    existing_dir.mkdir()
    real_access = os.access

    def _deny_dir(path: object, mode: int) -> bool:
        if mode == os.W_OK and Path(str(path)) in {existing_dir, tmp_path}:
            return False
        return real_access(path, mode)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "access", _deny_dir)
    existing_checks = {c.name: c for c in run_doctor_checks(EXAMPLE_PROFILE, EXAMPLE_SEED, existing_dir)}
    assert existing_checks["data_dir"].status == "FAIL"
    assert existing_checks["data_dir"].detail == "not writable"

    missing_dir = tmp_path / "missing_data"
    missing_checks = {c.name: c for c in run_doctor_checks(EXAMPLE_PROFILE, EXAMPLE_SEED, missing_dir)}
    assert missing_checks["data_dir"].status == "FAIL"
    assert "parent is not writable" in missing_checks["data_dir"].detail


def test_doctor_fails_on_non_dir_data_path_and_non_file_db(tmp_path: Path) -> None:
    """Regular file as data_dir and directory as jobs.db both fail cleanly."""
    file_as_dir = tmp_path / "not_a_dir"
    file_as_dir.write_text("file", encoding="utf-8")
    checks_file = {c.name: c for c in run_doctor_checks(EXAMPLE_PROFILE, EXAMPLE_SEED, file_as_dir)}
    assert checks_file["data_dir"].status == "FAIL"
    assert checks_file["data_dir"].detail == "configured path is not a directory"

    data_dir = tmp_path / "data_with_dir_db"
    (data_dir / "jobs.db").mkdir(parents=True)
    checks_db = {c.name: c for c in run_doctor_checks(EXAMPLE_PROFILE, EXAMPLE_SEED, data_dir)}
    assert checks_db["sqlite_db"].status == "FAIL"
    assert checks_db["sqlite_db"].detail == "DB path is not a regular file"


def test_doctor_formats_fail_when_required_check_fails() -> None:
    """Both human-readable and JSON formatters fail when a required check has status FAIL."""
    checks = [
        CheckResult("profile", "FAIL", True, "missing"),
        CheckResult("chrome_bin", "WARN", False, "not found"),
    ]
    text, text_passed = format_doctor_report(checks)
    assert text_passed is False and "Result: FAIL" in text

    raw_json, json_passed = format_doctor_json(checks)
    payload = json.loads(raw_json)
    assert json_passed is False and payload["passed"] is False and payload["result"] == "FAIL"
