"""Read-only environment, config, SQLite schema, and secret-redacted health checks."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import yaml

from .llm import redact_secrets
from .tailor import _find_chrome_executable

REQUIRED_TABLES = frozenset(
    {"companies", "jobs", "resume_versions", "contacts", "applications", "outreach_touches", "interviews"}
)
ALLOWED_LLM_PROVIDERS = frozenset({"offline", "openai", "gemini"})
REDACTED_ENV_KEYS = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "DISCORD_WEBHOOK_URL",
)


@dataclass(frozen=True)
class CheckResult:
    """Single read-only doctor check outcome."""

    name: str
    status: str
    required: bool
    detail: str


def _load_yaml_mapping(path: Path) -> tuple[dict[str, object] | None, str | None]:
    if not path.exists() or not path.is_file():
        return None, f"{path.name} missing"
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return None, f"{path.name} invalid ({type(exc).__name__})"
    if not isinstance(loaded, dict):
        return None, f"{path.name} is not a YAML mapping"
    return loaded, None


def _check_profile(profile_path: Path) -> CheckResult:
    _, err = _load_yaml_mapping(profile_path)
    if err:
        return CheckResult("profile", "FAIL", True, err)
    return CheckResult("profile", "OK", True, f"{profile_path.name} (valid YAML mapping)")


def _check_seed(seed_path: Path) -> CheckResult:
    loaded, err = _load_yaml_mapping(seed_path)
    if err or loaded is None:
        return CheckResult("seed", "FAIL", True, err or f"{seed_path.name} invalid")
    companies = loaded.get("companies")
    if not isinstance(companies, list):
        return CheckResult("seed", "FAIL", True, f"{seed_path.name} missing 'companies' list")
    return CheckResult("seed", "OK", True, f"{seed_path.name} (valid YAML, {len(companies)} companies)")


def _nearest_existing_dir(path: Path) -> Path | None:
    current = path.resolve()
    for candidate in (current, *current.parents):
        if candidate.exists():
            return candidate
    return None


def _check_data_dir(data_dir: Path) -> CheckResult:
    if data_dir.exists():
        if not data_dir.is_dir():
            return CheckResult("data_dir", "FAIL", True, "configured path is not a directory")
        writable = os.access(data_dir, os.W_OK)
        return CheckResult(
            "data_dir", "OK" if writable else "FAIL", True, "exists, writable" if writable else "not writable"
        )
    ancestor = _nearest_existing_dir(data_dir)
    if ancestor and ancestor.is_dir() and os.access(ancestor, os.W_OK):
        return CheckResult("data_dir", "WARN", True, "not created yet (parent is writable)")
    return CheckResult("data_dir", "FAIL", True, "not created yet (parent is not writable)")


def _check_sqlite_db(db_path: Path) -> CheckResult:
    if not db_path.exists():
        return CheckResult("sqlite_db", "WARN", False, "not initialized yet (run `job-radar init`)")
    if not db_path.is_file():
        return CheckResult("sqlite_db", "FAIL", True, "DB path is not a regular file")
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}
    except (OSError, sqlite3.Error) as exc:
        return CheckResult("sqlite_db", "FAIL", True, f"unreadable DB ({type(exc).__name__})")
    missing = sorted(REQUIRED_TABLES - tables)
    if missing:
        return CheckResult("sqlite_db", "FAIL", True, f"missing tables: {', '.join(missing)}")
    return CheckResult("sqlite_db", "OK", True, f"{len(REQUIRED_TABLES)}/{len(REQUIRED_TABLES)} schema tables present")


def _check_chrome() -> CheckResult:
    chrome = _find_chrome_executable()
    if chrome:
        return CheckResult("chrome_bin", "OK", False, f"found ({Path(chrome).name})")
    return CheckResult("chrome_bin", "WARN", False, "not found (optional; needed for PDF rendering)")


def _check_redacted_env() -> list[CheckResult]:
    raw_provider = os.environ.get("JOB_RADAR_LLM_PROVIDER", "offline").strip().lower()
    provider_label = raw_provider if raw_provider in ALLOWED_LLM_PROVIDERS else "custom"
    checks = [CheckResult("llm_provider", "INFO", False, provider_label)]
    for key in REDACTED_ENV_KEYS:
        state = "set" if os.environ.get(key) else "unset"
        checks.append(CheckResult(f"env:{key}", "INFO", False, state))
    return checks


def run_doctor_checks(profile_path: Path, seed_path: Path, data_dir: Path) -> list[CheckResult]:
    """Run all read-only doctor diagnostics without creating or mutating any files."""
    return [
        _check_profile(profile_path),
        _check_seed(seed_path),
        _check_data_dir(data_dir),
        _check_sqlite_db(data_dir / "jobs.db"),
        _check_chrome(),
        *_check_redacted_env(),
    ]


def format_doctor_report(checks: list[CheckResult]) -> tuple[str, bool]:
    """Format doctor results into human-readable lines and compute overall pass status."""
    passed = all(c.status != "FAIL" for c in checks if c.required)
    lines = ["=== Job Radar Doctor (read-only) ==="]
    for check in checks:
        scope = "required" if check.required else "optional"
        lines.append(f"[{check.status:<4}] {check.name:<24} ({scope}): {check.detail}")
    lines.append(
        f"Result: {'PASS' if passed else 'FAIL'} ({'required checks OK' if passed else 'required check failed'})"
    )
    return "\n".join(lines), passed


def format_doctor_json(checks: list[CheckResult]) -> tuple[str, bool]:
    """Format doctor results as deterministic, strictly redacted JSON and compute pass status."""
    passed = all(c.status != "FAIL" for c in checks if c.required)
    payload = {
        "checks": [
            {
                "detail": redact_secrets(check.detail),
                "name": check.name,
                "required": check.required,
                "status": check.status,
            }
            for check in checks
        ],
        "mode": "read_only",
        "passed": passed,
        "result": "PASS" if passed else "FAIL",
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False), passed
