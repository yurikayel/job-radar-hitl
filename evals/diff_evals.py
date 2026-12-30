"""Deterministic evaluation baseline comparison and CI regression gate."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

CATEGORY_METRICS: tuple[tuple[str, str], ...] = (
    ("geo", "accuracy"),
    ("overlap", "accuracy"),
    ("retrieval", "recall_at_3"),
    ("contract_modality", "accuracy"),
)

REQUIRED_FACT_NUMERIC: tuple[str, ...] = ("f1", "fpr", "precision", "recall")
REQUIRED_TOP_KEYS: tuple[str, ...] = (
    "dataset_version",
    "dataset_sha256",
    "fact_audit",
    "geo",
    "overlap",
    "retrieval",
    "contract_modality",
)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _load_report(path: Path, label: str) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, [f"{label}: failed to read JSON ({type(exc).__name__})"]
    if not isinstance(data, dict):
        return None, [f"{label}: report root must be a JSON object"]
    return data, []


def _validate_fact_audit(fact: Any, label: str) -> list[str]:
    if not isinstance(fact, dict):
        return [f"{label}: missing or invalid 'fact_audit' object"]
    errors: list[str] = []
    for key in REQUIRED_FACT_NUMERIC:
        if key not in fact or not _is_finite_number(fact[key]):
            errors.append(f"{label}: missing or invalid 'fact_audit.{key}'")
    escapes = fact.get("critical_escapes")
    if not isinstance(escapes, list) or not all(isinstance(item, str) for item in escapes):
        errors.append(f"{label}: missing or invalid 'fact_audit.critical_escapes' list")
    return errors


def _validate_categories(report: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for section, metric in CATEGORY_METRICS:
        block = report.get(section)
        if not isinstance(block, dict):
            errors.append(f"{label}: missing or invalid '{section}' object")
            continue
        if metric not in block or not _is_finite_number(block[metric]):
            errors.append(f"{label}: missing or invalid '{section}.{metric}'")
    return errors


def validate_report(report: dict[str, Any], label: str) -> list[str]:
    """Validate required keys and value types in an eval_report.json payload."""
    errors = [f"{label}: missing required key '{key}'" for key in REQUIRED_TOP_KEYS if key not in report]
    if "fact_audit" in report:
        errors.extend(_validate_fact_audit(report["fact_audit"], label))
    errors.extend(_validate_categories(report, label))
    return errors


def _delta(current: float, baseline: float) -> float:
    diff = round(current - baseline, 6)
    return 0.0 if diff == 0.0 else diff


def _build_metric_entry(baseline: float, current: float) -> dict[str, float]:
    return {
        "baseline": round(baseline, 6),
        "current": round(current, 6),
        "delta": _delta(current, baseline),
    }


def _check_primary_regressions(
    base: dict[str, Any],
    curr: dict[str, Any],
    tolerance: float,
) -> list[str]:
    failures: list[str] = []
    base_fact, curr_fact = base["fact_audit"], curr["fact_audit"]
    if float(curr_fact["f1"]) < float(base_fact["f1"]) - tolerance:
        failures.append(f"f1 regressed: {curr_fact['f1']:.4f} < {base_fact['f1']:.4f} (tol={tolerance})")
    if float(curr_fact["fpr"]) > float(base_fact["fpr"]) + tolerance:
        failures.append(f"fpr regressed: {curr_fact['fpr']:.4f} > {base_fact['fpr']:.4f} (tol={tolerance})")
    base_r3 = float(base["retrieval"]["recall_at_3"])
    curr_r3 = float(curr["retrieval"]["recall_at_3"])
    if curr_r3 < base_r3:
        failures.append(f"recall_at_3 regressed: {curr_r3:.4f} < {base_r3:.4f}")
    escapes = curr_fact["critical_escapes"]
    if escapes:
        failures.append(f"critical_escapes > 0: {len(escapes)} ({', '.join(escapes)})")
    return failures


def _check_category_regressions(
    base: dict[str, Any],
    curr: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    categories: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for section, metric in CATEGORY_METRICS:
        b_val = float(base[section][metric])
        c_val = float(curr[section][metric])
        categories[section] = {
            "metric": metric,
            **_build_metric_entry(b_val, c_val),
        }
        if c_val < b_val and section != "retrieval":
            failures.append(f"{section}.{metric} regressed: {c_val:.4f} < {b_val:.4f}")
    return categories, failures


def compare_reports(
    baseline: dict[str, Any],
    current: dict[str, Any],
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Compare candidate eval report against baseline and return structured diff summary."""
    if not _is_finite_number(tolerance) or tolerance < 0:
        return {
            "categories": {},
            "failures": ["invalid tolerance: must be a finite number >= 0"],
            "metrics": {},
            "passed": False,
            "tolerance": 0.0,
        }
    errors = validate_report(baseline, "baseline") + validate_report(current, "current")
    if errors:
        return {
            "categories": {},
            "failures": errors,
            "metrics": {},
            "passed": False,
            "tolerance": float(tolerance),
        }
    base_fact, curr_fact = baseline["fact_audit"], current["fact_audit"]
    metrics = {
        "critical_escapes": _build_metric_entry(
            float(len(base_fact["critical_escapes"])),
            float(len(curr_fact["critical_escapes"])),
        ),
        "f1": _build_metric_entry(float(base_fact["f1"]), float(curr_fact["f1"])),
        "fpr": _build_metric_entry(float(base_fact["fpr"]), float(curr_fact["fpr"])),
        "recall_at_3": _build_metric_entry(
            float(baseline["retrieval"]["recall_at_3"]),
            float(current["retrieval"]["recall_at_3"]),
        ),
    }
    failures = _check_primary_regressions(baseline, current, float(tolerance))
    categories, cat_failures = _check_category_regressions(baseline, current)
    failures.extend(cat_failures)
    return {
        "baseline_dataset_sha256": str(baseline["dataset_sha256"]),
        "baseline_dataset_version": str(baseline["dataset_version"]),
        "categories": categories,
        "current_dataset_sha256": str(current["dataset_sha256"]),
        "current_dataset_version": str(current["dataset_version"]),
        "failures": failures,
        "metrics": metrics,
        "passed": len(failures) == 0,
        "tolerance": float(tolerance),
    }


def format_markdown(summary: dict[str, Any]) -> str:
    """Render a deterministic Markdown regression report with zero filesystem paths."""
    status_label = "PASS" if summary["passed"] else "FAIL"
    lines = [
        "# Evaluation Regression Diff Report",
        "",
        f"- **Status:** `{status_label}`",
        f"- **Tolerance:** `{summary['tolerance']}`",
    ]
    if "baseline_dataset_version" in summary:
        lines.append(
            f"- **Dataset Version:** `{summary['baseline_dataset_version']}` -> `{summary['current_dataset_version']}`"
        )
    if summary["metrics"]:
        lines.extend(
            [
                "",
                "| Metric | Baseline | Current | Delta |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for key in ("f1", "fpr", "recall_at_3", "critical_escapes"):
            row = summary["metrics"][key]
            lines.append(f"| `{key}` | {row['baseline']:.4f} | {row['current']:.4f} | {row['delta']:+.4f} |")
    if summary["categories"]:
        lines.extend(
            [
                "",
                "| Category | Metric | Baseline | Current | Delta |",
                "| :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for name in sorted(summary["categories"]):
            row = summary["categories"][name]
            lines.append(
                f"| `{name}` | `{row['metric']}` | {row['baseline']:.4f} | {row['current']:.4f} | {row['delta']:+.4f} |"
            )
    if summary["failures"]:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {item}" for item in summary["failures"])
    return "\n".join(lines) + "\n"


def format_json(summary: dict[str, Any]) -> str:
    """Render deterministic JSON output with sorted keys and zero filesystem paths."""
    return json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare candidate eval_report.json against a baseline JSON")
    parser.add_argument("--baseline", required=True, help="Path to baseline eval_report.json")
    parser.add_argument("--current", required=True, help="Path to candidate eval_report.json")
    parser.add_argument("--tolerance", type=float, default=0.0, help="Allowed tolerance for F1/FPR deltas")
    parser.add_argument("--json", action="store_true", help="Emit deterministic sorted JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on zero regressions and 1 on any regression or invalid input."""
    args = _build_parser().parse_args(argv)
    baseline, base_errs = _load_report(Path(args.baseline), "baseline")
    current, curr_errs = _load_report(Path(args.current), "current")
    if base_errs or curr_errs or baseline is None or current is None:
        summary: dict[str, Any] = {
            "categories": {},
            "failures": base_errs + curr_errs,
            "metrics": {},
            "passed": False,
            "tolerance": float(args.tolerance) if _is_finite_number(args.tolerance) else 0.0,
        }
    else:
        summary = compare_reports(baseline, current, tolerance=args.tolerance)
    output = format_json(summary) if args.json else format_markdown(summary)
    print(output, end="")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
