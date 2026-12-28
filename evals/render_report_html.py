"""Offline, self-contained HTML dashboard generator for deterministic evaluation reports."""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EVALS_DIR = REPO_ROOT / "evals"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))

from job_radar.tailor import load_profile
from run_evals import (
    CASES_PATH,
    EXAMPLE_PROFILE_PATH,
    MAX_FPR,
    MIN_F1,
    MIN_FACT_CASES,
    _build_chunk_map,
    _evaluate_fact_case,
    _load_cases,
    _make_todo_profile,
    eval_contract_detection,
    eval_fact_audit,
    eval_geo_classification,
    eval_hybrid_retrieval,
    eval_overlap_window,
)

DEFAULT_OUT_PATH = REPO_ROOT / "examples" / "output" / "eval_dashboard_sample.html"

INLINE_CSS = """
:root {
  --bg: #f6f8fb;
  --surface: #ffffff;
  --border: #d8e0ea;
  --text: #16202a;
  --muted: #526173;
  --accent: #1d4ed8;
  --ok-bg: #e7f6ec;
  --ok-fg: #14532d;
  --bad-bg: #fdecec;
  --bad-fg: #7f1d1d;
  --warn-bg: #fff6e5;
  --warn-fg: #7c4a03;
  --bar-track: #e6ecf2;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 28px 20px 44px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
}
.container { max-width: 1040px; margin: 0 auto; }
header {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  margin-bottom: 20px;
}
h1 { margin: 0; font-size: 1.55rem; letter-spacing: -0.01em; }
h2 { margin: 0 0 12px; font-size: 1.05rem; color: var(--text); }
.subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
.badge {
  display: inline-block;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 700;
  letter-spacing: 0.03em;
}
.badge-pass { background: var(--ok-bg); color: var(--ok-fg); border: 1px solid #b7e4c7; }
.badge-fail { background: var(--bad-bg); color: var(--bad-fg); border: 1px solid #f5c2c7; }
.meta {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 12px 16px;
  margin-bottom: 18px;
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 10px;
  font-size: 0.86rem;
}
.meta code {
  display: block;
  margin-top: 2px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.78rem;
  word-break: break-all;
  color: var(--text);
}
.meta-label { color: var(--muted); font-weight: 600; font-size: 0.76rem; text-transform: uppercase; }
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 14px 16px;
}
.kpi-label { font-size: 0.78rem; color: var(--muted); text-transform: uppercase; font-weight: 600; }
.kpi-value { font-size: 1.5rem; font-weight: 700; margin: 4px 0 2px; }
.kpi-target { font-size: 0.78rem; color: var(--muted); }
.grid-two {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 16px;
  margin-bottom: 18px;
}
.matrix {
  width: 100%;
  border-collapse: collapse;
  text-align: center;
  font-size: 0.88rem;
}
.matrix th, .matrix td {
  border: 1px solid var(--border);
  padding: 12px 10px;
}
.matrix th { background: #f0f4f8; color: var(--muted); font-weight: 600; font-size: 0.8rem; }
.cell-good { background: var(--ok-bg); color: var(--ok-fg); font-weight: 700; font-size: 1.15rem; }
.cell-bad { background: var(--bad-bg); color: var(--bad-fg); font-weight: 700; font-size: 1.15rem; }
.cell-zero { background: #fafbfd; color: var(--muted); font-weight: 600; font-size: 1.15rem; }
table.data {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
}
table.data th, table.data td {
  border-bottom: 1px solid var(--border);
  padding: 9px 10px;
  text-align: left;
}
table.data th { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; }
.bar-row { margin-bottom: 10px; }
.bar-head {
  display: flex;
  justify-content: space-between;
  font-size: 0.84rem;
  margin-bottom: 4px;
}
.bar-track {
  width: 100%;
  height: 10px;
  background: var(--bar-track);
  border-radius: 999px;
  overflow: hidden;
}
.bar-fill { height: 100%; background: var(--accent); border-radius: 999px; }
.pill {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 700;
}
.pill-pass { background: var(--ok-bg); color: var(--ok-fg); }
.pill-fail { background: var(--bad-bg); color: var(--bad-fg); }
footer { margin-top: 20px; font-size: 0.8rem; color: var(--muted); text-align: center; }
"""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def compute_category_breakdown(cases: list[dict[str, Any]], profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate case counts and pass/fail totals per evaluation category."""
    todo_profile = _make_todo_profile(profile)
    chunk_map = _build_chunk_map(profile)
    grouped: dict[str, dict[str, Any]] = {}
    for case in cases:
        cat = str(case.get("category", "uncategorized"))
        bucket = grouped.setdefault(cat, {"category": cat, "total": 0, "passed": 0, "expected_flag": 0})
        flagged = bool(_evaluate_fact_case(case, profile, todo_profile, chunk_map))
        expected = bool(case["should_flag"])
        bucket["total"] += 1
        bucket["expected_flag"] += int(expected)
        bucket["passed"] += int(flagged == expected)
    return sorted(grouped.values(), key=lambda item: (-item["total"], item["category"]))


def collect_dashboard_summary(
    cases_path: Path = CASES_PATH, profile_path: Path = EXAMPLE_PROFILE_PATH
) -> dict[str, Any]:
    """Run all deterministic evaluation suites and return structured dashboard data."""
    data, dataset_version, dataset_sha256 = _load_cases(cases_path)
    profile = load_profile(profile_path)
    fact_cases = data["fact_audit_cases"]
    fact = eval_fact_audit(fact_cases, profile)
    categories = compute_category_breakdown(fact_cases, profile)
    geo = eval_geo_classification(data["geo_cases"])
    ov = eval_overlap_window(data["overlap_cases"])
    ret = eval_hybrid_retrieval(data["retrieval_cases"], profile)
    contract = eval_contract_detection(data.get("contract_cases", []))
    passed = (
        fact["total"] >= MIN_FACT_CASES
        and fact["precision"] >= 0.90
        and fact["recall"] >= 0.90
        and fact["f1"] >= MIN_F1
        and fact["fpr"] <= MAX_FPR
        and not fact["critical_escapes"]
        and geo[0] == 1.0
        and ov[0] == 1.0
        and ret[0] == 1.0
        and (contract[2] == 0 or contract[0] == 1.0)
    )
    return {
        "dataset_version": dataset_version,
        "dataset_sha256": dataset_sha256,
        "passed": passed,
        "fact_audit": fact,
        "categories": categories,
        "geo": {"accuracy": geo[0], "passed": geo[1], "total": geo[2]},
        "overlap": {"accuracy": ov[0], "passed": ov[1], "total": ov[2]},
        "retrieval": {"recall_at_3": ret[0], "hits": ret[1], "total": ret[2]},
        "contract_modality": {"accuracy": contract[0], "passed": contract[1], "total": contract[2]},
    }


def _render_kpis(fact: dict[str, Any]) -> str:
    cards = [
        ("Precision", f"{fact['precision'] * 100:.1f}%", "Target >= 90.0%"),
        ("Recall", f"{fact['recall'] * 100:.1f}%", "Target >= 90.0%"),
        ("F1 Score", f"{fact['f1']:.4f}", f"Target >= {MIN_F1:.2f}"),
        ("FPR", f"{fact['fpr'] * 100:.1f}%", f"Target <= {MAX_FPR * 100:.1f}%"),
        ("Total Cases", str(fact["total"]), f"Target >= {MIN_FACT_CASES}"),
    ]
    items = [
        f'<div class="card"><div class="kpi-label">{_esc(label)}</div>'
        f'<div class="kpi-value">{_esc(value)}</div>'
        f'<div class="kpi-target">{_esc(target)}</div></div>'
        for label, value, target in cards
    ]
    return "\n".join(items)


def _render_confusion_matrix(fact: dict[str, Any]) -> str:
    fp_cls = "cell-bad" if fact["fp"] else "cell-zero"
    fn_cls = "cell-bad" if fact["fn"] else "cell-zero"
    return (
        '<table class="matrix" aria-label="Confusion matrix">'
        "<thead><tr><th>Actual \\ Predicted</th><th>Flagged (Positive)</th><th>Allowed (Negative)</th></tr></thead>"
        "<tbody>"
        f'<tr><th>Should Flag</th><td class="cell-good">TP: {_esc(fact["tp"])}</td>'
        f'<td class="{fn_cls}">FN: {_esc(fact["fn"])}</td></tr>'
        f'<tr><th>Should Allow</th><td class="{fp_cls}">FP: {_esc(fact["fp"])}</td>'
        f'<td class="cell-good">TN: {_esc(fact["tn"])}</td></tr>'
        "</tbody></table>"
    )


def _render_category_bars(categories: list[dict[str, Any]], total_cases: int) -> str:
    denom = max(total_cases, 1)
    rows: list[str] = []
    for item in categories:
        count = int(item["total"])
        passed = int(item["passed"])
        pct = count / denom * 100.0
        rows.append(
            '<div class="bar-row">'
            f'<div class="bar-head"><span>{_esc(item["category"])}</span>'
            f"<span>{_esc(passed)}/{_esc(count)} passed ({pct:.1f}%)</span></div>"
            f'<div class="bar-track"><div class="bar-fill" style="width: {pct:.1f}%"></div></div>'
            "</div>"
        )
    return "\n".join(rows)


def _render_secondary_suites(summary: dict[str, Any]) -> str:
    suites = [
        ("Geo / US-Only Classification", summary["geo"]["accuracy"], summary["geo"]["passed"], summary["geo"]["total"]),
        (
            "Overlap Window (40%-59%)",
            summary["overlap"]["accuracy"],
            summary["overlap"]["passed"],
            summary["overlap"]["total"],
        ),
        (
            "Hybrid Retrieval Recall@3",
            summary["retrieval"]["recall_at_3"],
            summary["retrieval"]["hits"],
            summary["retrieval"]["total"],
        ),
        (
            "Contract / Modality Detection",
            summary["contract_modality"]["accuracy"],
            summary["contract_modality"]["passed"],
            summary["contract_modality"]["total"],
        ),
    ]
    rows: list[str] = []
    for name, rate, ok_count, total in suites:
        is_pass = total == 0 or rate == 1.0
        pill_cls = "pill-pass" if is_pass else "pill-fail"
        status = "PASS" if is_pass else "FAIL"
        rows.append(
            f"<tr><td>{_esc(name)}</td><td>{rate * 100:.1f}% ({_esc(ok_count)}/{_esc(total)})</td>"
            f'<td>100.0%</td><td><span class="pill {pill_cls}">{status}</span></td></tr>'
        )
    return "\n".join(rows)


def _render_diagnostics(fact: dict[str, Any]) -> str:
    escapes = fact.get("critical_escapes", [])
    fps = fact.get("false_positives", [])
    esc_text = ", ".join(_esc(item) for item in escapes) if escapes else "None (0)"
    fp_text = ", ".join(_esc(item) for item in fps) if fps else "None (0)"
    return (
        '<div class="card"><h2>Safety Diagnostics</h2>'
        f"<p><strong>Critical Adversarial Escapes:</strong> {esc_text}</p>"
        f"<p><strong>False Positives:</strong> {fp_text}</p></div>"
    )


def render_dashboard_html(summary: dict[str, Any]) -> str:
    """Render a self-contained HTML dashboard with strict escaping and zero external assets."""
    fact = summary["fact_audit"]
    overall_pass = bool(summary.get("passed"))
    badge_cls = "badge-pass" if overall_pass else "badge-fail"
    badge_text = "ALL GATES PASS" if overall_pass else "GATE FAILURE"
    version = _esc(summary["dataset_version"])
    sha256 = _esc(summary["dataset_sha256"])
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="UTF-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        f"<title>job-radar-hitl Evaluation Dashboard v{version}</title>\n"
        f"<style>{INLINE_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="container">\n'
        "<header>\n"
        "<div><h1>job-radar-hitl · Evaluation Dashboard</h1>"
        '<div class="subtitle">Deterministic, offline anti-hallucination &amp; retrieval report</div></div>\n'
        f'<span class="badge {badge_cls}">{badge_text}</span>\n'
        "</header>\n"
        '<section class="meta">\n'
        f'<div><span class="meta-label">Dataset Version</span><code>{version}</code></div>\n'
        f'<div><span class="meta-label">Dataset SHA-256</span><code>{sha256}</code></div>\n'
        "</section>\n"
        f'<section class="kpis">{_render_kpis(fact)}</section>\n'
        '<section class="grid-two">\n'
        f'<div class="card"><h2>Confusion Matrix (Fact Audit)</h2>{_render_confusion_matrix(fact)}</div>\n'
        f'<div class="card"><h2>Distribution by Category</h2>'
        f"{_render_category_bars(summary['categories'], fact['total'])}</div>\n"
        "</section>\n"
        '<section class="card" style="margin-bottom: 18px;">\n'
        "<h2>Additional Deterministic Suites</h2>\n"
        '<table class="data"><thead><tr><th>Suite</th><th>Result</th><th>Target</th><th>Status</th></tr></thead>'
        f"<tbody>{_render_secondary_suites(summary)}</tbody></table>\n"
        "</section>\n"
        f"{_render_diagnostics(fact)}\n"
        "<footer>Self-contained offline artifact · Zero external scripts, fonts, or network calls.</footer>\n"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


def main() -> int:
    """Generate the offline HTML evaluation dashboard and exit non-zero on gate failure."""
    parser = argparse.ArgumentParser(description="Render offline HTML evaluation dashboard")
    parser.add_argument("--cases", default=None, help="Optional path to evaluation cases JSON")
    parser.add_argument("--out", default=str(DEFAULT_OUT_PATH), help="Output HTML path")
    args = parser.parse_args()

    cases_path = Path(args.cases) if args.cases else CASES_PATH
    summary = collect_dashboard_summary(cases_path=cases_path, profile_path=EXAMPLE_PROFILE_PATH)
    html_doc = render_dashboard_html(summary)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote offline eval dashboard: {out_path} ({summary['fact_audit']['total']} cases)")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
