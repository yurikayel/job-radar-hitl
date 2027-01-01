"""Deterministic CI guard ensuring committed sample reports stay synced with live eval runners."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = REPO_ROOT / "evals"
SAMPLES_DIR = REPO_ROOT / "examples" / "output"
MUTANT_DOC_PATHS = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs" / "ARCHITECTURE.md",
    REPO_ROOT / "docs" / "EVAL_ONCALL_RUNBOOK.md",
)
MUTANT_COUNT_RE = re.compile(r"(?<!\d)(\d+)(?:`?\s+(?:isolated\s+)?mutants\b(?!:)|-mutant\b|/(\d+)\s+killed\b)")


def _norm_lf(text: str) -> str:
    return text.replace("\r\n", "\n")


def test_ablation_sample_matches_current_output() -> None:
    """Committed ablation_sample.md must match live run_ablation() byte-for-byte (LF-normalized)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from ablate_retrieval import run_ablation

    expected, violations = run_ablation(check=False)
    assert violations == []
    committed = (SAMPLES_DIR / "ablation_sample.md").read_text(encoding="utf-8")
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/ablation_sample.md drifted; regenerate with: "
        "python evals/ablate_retrieval.py --write-report examples/output/ablation_sample.md"
    )


def test_red_team_sample_matches_current_output() -> None:
    """Committed red_team_sample.md must match live red-team report byte-for-byte (LF-normalized)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from red_team_prompt_injection import format_red_team_report, run_red_team_suite

    expected = format_red_team_report(run_red_team_suite())
    committed = (SAMPLES_DIR / "red_team_sample.md").read_text(encoding="utf-8")
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/red_team_sample.md drifted; regenerate with: "
        "python evals/red_team_prompt_injection.py --write-report examples/output/red_team_sample.md"
    )


def test_eval_report_baseline_matches_current_output() -> None:
    """Committed eval_report_baseline.json must match live run_evals() JSON/LF bytes."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from job_radar.tailor import load_profile
    from job_radar.telemetry import Tracer
    from run_evals import (
        CASES_PATH,
        EXAMPLE_PROFILE_PATH,
        _build_json_payload,
        _format_report,
        _load_cases,
        _run_traced_suite,
    )

    data, dataset_version, dataset_sha256 = _load_cases(CASES_PATH)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    fact, metrics = _run_traced_suite(data, profile, Tracer())
    _, passed = _format_report(
        fact,
        metrics["geo"],
        metrics["overlap"],
        metrics["retrieval"],
        metrics["contract"],
        dataset_version,
        dataset_sha256,
    )
    assert passed is True
    payload = _build_json_payload(fact, metrics, dataset_version, dataset_sha256, passed)
    expected = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    committed = (SAMPLES_DIR / "eval_report_baseline.json").read_text(encoding="utf-8")
    assert json.loads(committed) == payload, (
        "examples/output/eval_report_baseline.json JSON drifted; regenerate with: "
        "python evals/run_evals.py --json-out examples/output/eval_report_baseline.json"
    )
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/eval_report_baseline.json drifted; regenerate with: "
        "python evals/run_evals.py --json-out examples/output/eval_report_baseline.json"
    )


def test_eval_report_sample_matches_current_output() -> None:
    """Committed eval_report_sample.md must match live run_evals() Markdown bytes (LF-normalized)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from job_radar.tailor import load_profile
    from job_radar.telemetry import Tracer
    from run_evals import (
        CASES_PATH,
        EXAMPLE_PROFILE_PATH,
        _format_report,
        _load_cases,
        _run_traced_suite,
    )

    data, dataset_version, dataset_sha256 = _load_cases(CASES_PATH)
    profile = load_profile(EXAMPLE_PROFILE_PATH)
    fact, metrics = _run_traced_suite(data, profile, Tracer())
    expected, passed = _format_report(
        fact,
        metrics["geo"],
        metrics["overlap"],
        metrics["retrieval"],
        metrics["contract"],
        dataset_version,
        dataset_sha256,
    )
    assert passed is True
    committed = (SAMPLES_DIR / "eval_report_sample.md").read_text(encoding="utf-8")
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/eval_report_sample.md drifted; regenerate with: "
        "python evals/run_evals.py --markdown-out examples/output/eval_report_sample.md"
    )


def test_eval_dashboard_sample_matches_current_output() -> None:
    """Committed eval_dashboard_sample.html must match live render_dashboard_html() bytes (LF-normalized)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from render_report_html import collect_dashboard_summary, render_dashboard_html

    summary = collect_dashboard_summary()
    assert summary["passed"] is True
    expected = render_dashboard_html(summary)
    committed = (SAMPLES_DIR / "eval_dashboard_sample.html").read_text(encoding="utf-8")
    assert _norm_lf(committed) == _norm_lf(expected), (
        "examples/output/eval_dashboard_sample.html drifted; regenerate with: "
        "python evals/render_report_html.py --out examples/output/eval_dashboard_sample.html"
    )


def test_docs_match_live_mutant_count() -> None:
    """README, ARCHITECTURE, and EVAL_ONCALL_RUNBOOK must match live len(MUTANTS)."""
    if str(EVALS_DIR) not in sys.path:
        sys.path.insert(0, str(EVALS_DIR))
    from mutate_grounding import MUTANTS

    expected = str(len(MUTANTS))
    mismatches: list[str] = []
    for doc_path in MUTANT_DOC_PATHS:
        text = doc_path.read_text(encoding="utf-8")
        rel = doc_path.relative_to(REPO_ROOT).as_posix()
        matches = list(MUTANT_COUNT_RE.finditer(text))
        if not matches:
            mismatches.append(f"{rel}: no mutant count declaration found")
        for match in matches:
            counts = [g for g in match.groups() if g is not None]
            if any(count != expected for count in counts):
                mismatches.append(f"{rel}: '{match.group(0)}' != expected {expected}")
    assert mismatches == [], "Mutant count doc drift detected:\n" + "\n".join(mismatches)
