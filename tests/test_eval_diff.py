"""Tests for deterministic eval baseline comparison and regression gate."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
EVALS_DIR = REPO_ROOT / "evals"
BASELINE_PATH = REPO_ROOT / "examples" / "output" / "eval_report_baseline.json"
SCRIPT_PATH = EVALS_DIR / "diff_evals.py"


def _load_diff_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("diff_evals", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


diff_evals = _load_diff_module()
compare_reports = diff_evals.compare_reports
format_json = diff_evals.format_json
format_markdown = diff_evals.format_markdown
main = diff_evals.main


def _load_baseline() -> dict[str, Any]:
    return json.loads(BASELINE_PATH.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_zero_regression_passes_and_has_zero_deltas() -> None:
    """Comparing the committed baseline against itself must pass with zero deltas."""
    baseline = _load_baseline()
    summary = compare_reports(baseline, copy.deepcopy(baseline))
    assert summary["passed"] is True
    assert summary["failures"] == []
    assert summary["metrics"]["f1"]["delta"] == 0.0
    assert summary["metrics"]["fpr"]["delta"] == 0.0
    assert summary["metrics"]["recall_at_3"]["delta"] == 0.0
    assert summary["metrics"]["critical_escapes"]["delta"] == 0.0
    for cat in ("geo", "overlap", "retrieval", "contract_modality"):
        assert summary["categories"][cat]["delta"] == 0.0


def test_f1_regression_fails_and_respects_tolerance() -> None:
    """F1 below baseline - tol must fail; within tolerance must pass."""
    baseline = _load_baseline()
    current = copy.deepcopy(baseline)
    current["fact_audit"]["f1"] = baseline["fact_audit"]["f1"] - 0.02
    failed = compare_reports(baseline, current, tolerance=0.0)
    assert failed["passed"] is False
    assert any("f1 regressed" in item for item in failed["failures"])
    assert failed["metrics"]["f1"]["delta"] == -0.02

    tolerated = compare_reports(baseline, current, tolerance=0.025)
    assert tolerated["passed"] is True


def test_fpr_regression_fails_and_respects_tolerance() -> None:
    """FPR above baseline + tol must fail; within tolerance must pass."""
    baseline = _load_baseline()
    current = copy.deepcopy(baseline)
    current["fact_audit"]["fpr"] = baseline["fact_audit"]["fpr"] + 0.05
    failed = compare_reports(baseline, current, tolerance=0.01)
    assert failed["passed"] is False
    assert any("fpr regressed" in item for item in failed["failures"])
    assert failed["metrics"]["fpr"]["delta"] == 0.05

    tolerated = compare_reports(baseline, current, tolerance=0.05)
    assert tolerated["passed"] is True


def test_recall_at_3_regression_fails_even_with_tolerance() -> None:
    """Recall@3 drop must fail regardless of F1/FPR tolerance."""
    baseline = _load_baseline()
    current = copy.deepcopy(baseline)
    current["retrieval"]["recall_at_3"] = baseline["retrieval"]["recall_at_3"] - 0.1
    summary = compare_reports(baseline, current, tolerance=0.5)
    assert summary["passed"] is False
    assert any("recall_at_3 regressed" in item for item in summary["failures"])
    assert summary["metrics"]["recall_at_3"]["delta"] == -0.1


def test_critical_escape_fails_even_when_rates_match() -> None:
    """Any critical escape in candidate must fail immediately."""
    baseline = _load_baseline()
    current = copy.deepcopy(baseline)
    current["fact_audit"]["critical_escapes"] = ["adv-critical-1"]
    summary = compare_reports(baseline, current, tolerance=0.5)
    assert summary["passed"] is False
    assert any("critical_escapes > 0" in item for item in summary["failures"])
    assert summary["metrics"]["critical_escapes"]["delta"] == 1.0


def test_category_accuracy_regression_fails() -> None:
    """Per-category pass-rate drop in geo/overlap/contract_modality must fail."""
    baseline = _load_baseline()
    for section in ("geo", "overlap", "contract_modality"):
        current = copy.deepcopy(baseline)
        current[section]["accuracy"] = baseline[section]["accuracy"] - 0.1
        summary = compare_reports(baseline, current)
        assert summary["passed"] is False
        assert any(f"{section}.accuracy regressed" in item for item in summary["failures"])


def test_missing_keys_and_invalid_types_fail_closed() -> None:
    """Missing required keys, non-numeric metrics, bools, and non-list escapes must fail."""
    baseline = _load_baseline()
    missing_top = copy.deepcopy(baseline)
    del missing_top["retrieval"]
    assert compare_reports(baseline, missing_top)["passed"] is False

    missing_nested = copy.deepcopy(baseline)
    del missing_nested["fact_audit"]["f1"]
    assert compare_reports(baseline, missing_nested)["passed"] is False

    bool_metric = copy.deepcopy(baseline)
    bool_metric["fact_audit"]["f1"] = True
    assert compare_reports(baseline, bool_metric)["passed"] is False

    bad_escapes = copy.deepcopy(baseline)
    bad_escapes["fact_audit"]["critical_escapes"] = 0
    assert compare_reports(baseline, bad_escapes)["passed"] is False

    nan_metric = copy.deepcopy(baseline)
    nan_metric["fact_audit"]["fpr"] = float("nan")
    assert compare_reports(baseline, nan_metric)["passed"] is False


def test_deterministic_json_and_markdown_have_no_absolute_paths(tmp_path: Path) -> None:
    """JSON and Markdown outputs must be byte-stable and omit filesystem paths."""
    baseline = _load_baseline()
    summary = compare_reports(baseline, copy.deepcopy(baseline))
    json_a = format_json(summary)
    json_b = format_json(summary)
    assert json_a == json_b
    parsed = json.loads(json_a)
    assert json_a == json.dumps(parsed, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert str(REPO_ROOT) not in json_a
    assert str(tmp_path) not in json_a

    md_a = format_markdown(summary)
    md_b = format_markdown(summary)
    assert md_a == md_b
    assert "PASS" in md_a
    assert str(REPO_ROOT) not in md_a


def test_cli_smoke_pass_and_fail_exit_codes(tmp_path: Path) -> None:
    """Standalone diff_evals.py CLI exits 0 on pass and 1 on regression or bad JSON."""
    baseline = _load_baseline()
    ok_file = _write_json(tmp_path / "ok.json", baseline)
    proc_ok = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--baseline", str(BASELINE_PATH), "--current", str(ok_file), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert json.loads(proc_ok.stdout)["passed"] is True
    assert str(tmp_path) not in proc_ok.stdout

    regressed = copy.deepcopy(baseline)
    regressed["fact_audit"]["f1"] = 0.5
    bad_file = _write_json(tmp_path / "bad.json", regressed)
    proc_bad = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--baseline", str(BASELINE_PATH), "--current", str(bad_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 1
    assert "FAIL" in proc_bad.stdout
    assert "f1 regressed" in proc_bad.stdout

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-json", encoding="utf-8")
    assert main(["--baseline", str(BASELINE_PATH), "--current", str(corrupt)]) == 1
