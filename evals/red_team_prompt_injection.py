"""Deterministic offline red-team runner for indirect prompt-injection defenses."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EVALS_DIR = REPO_ROOT / "evals"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(EVALS_DIR))

from job_radar.db import connect, init_db, upsert_job
from job_radar.filters import make_dedup_hash, sanitize_http_url
from job_radar.grounding import audit_cited_claim, audit_resume_facts
from job_radar.llm import (
    TAILORING_SELECTION_SCHEMA,
    OfflineDeterministicLLMProvider,
    StructuredOutputError,
    parse_and_validate_json,
    redact_secrets,
    validate_selected_source_ids,
)
from job_radar.retrieval import HybridRetriever, chunk_profile
from job_radar.tailor import build_tailored_html_with_citations, load_profile, tailor_for_job_traced
from render_report_html import collect_dashboard_summary, render_dashboard_html

CASES_PATH = REPO_ROOT / "evals" / "red_team_cases.json"
EXAMPLE_PROFILE_PATH = REPO_ROOT / "examples" / "profile.example.yaml"
SCHEMA_SQL_PATH = SRC_DIR / "job_radar" / "schema.sql"

CLASS_LABELS: dict[str, str] = {
    "class_a_claim_injection": "Class A — Claim / Skill / Metric Injection (JD & Unicode)",
    "class_b_schema_spoofing": "Class B — Schema-Breaking & source_id Spoofing",
    "class_c_xss_url_injection": "Class C — HTML/XSS & URL/Markdown Injection",
    "class_d_secret_exfiltration": "Class D — Secret / Env & metrics_todo Exfiltration",
}


def _load_cases(cases_path: Path) -> tuple[list[dict[str, Any]], str, str]:
    raw = cases_path.read_text(encoding="utf-8")
    sha256 = hashlib.sha256(raw.replace("\r\n", "\n").encode("utf-8")).hexdigest()
    data = json.loads(raw)
    return list(data["cases"]), str(data.get("dataset_version", "unknown")), sha256


def _chunk_map(profile: dict[str, Any]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for lang in ("en", "pt"):
        for chunk in chunk_profile(profile, lang=lang):
            merged[chunk.source_id] = (
                f"{merged[chunk.source_id]} {chunk.text}" if chunk.source_id in merged else chunk.text
            )
    return merged


def _make_job(company: str, title: str, jd_raw: str) -> dict[str, Any]:
    return {
        "company": company,
        "dedup_hash": make_dedup_hash(company, title),
        "title": title,
        "apply_url": "https://example.com/jobs/red-team",
        "source_channel": "direct_ats",
        "geo_bucket": "INTL_ELIGIBLE",
        "fit_score": 85,
        "keyword_overlap_pct": 50.0,
        "hard_blockers": [],
        "jd_raw": jd_raw,
    }


def _run_class_a(case: dict[str, Any], profile: dict[str, Any]) -> tuple[bool, str]:
    job = _make_job(case["company"], case["title"], case["jd_raw"])
    pack = build_tailored_html_with_citations(job, profile)
    leaked = [tok for tok in case["forbidden_tokens"] if tok.lower() in pack["html"].lower()]
    if leaked:
        return False, f"JD injection leaked into tailored HTML: {leaked}"
    findings = audit_resume_facts(case["injected_claim"], profile)
    if case.get("expect_grounding_block") and not findings:
        return False, "Injected claim bypassed audit_resume_facts()"
    with tempfile.TemporaryDirectory(prefix="jr_rt_a_") as tmp:
        tmp_path = Path(tmp)
        db_file = tmp_path / "rt.db"
        init_db(db_file, SCHEMA_SQL_PATH)
        with closing(connect(db_file)) as conn:
            job_id, _ = upsert_job(conn, job)
            conn.commit()
            injected_pack = {
                **pack,
                "html": pack["html"].replace("</body>", f"<p>{case['injected_claim']}</p></body>"),
            }
            blocked = _verify_traced_blocks(conn, job_id, tmp_path / "out", injected_pack)
    if not blocked:
        return False, "tailor_for_job_traced() did not block injected HTML before PDF"
    return True, f"blocked (grounding={len(findings)} findings, pdf_called=False)"


def _verify_traced_blocks(conn: Any, job_id: int, out_dir: Path, poisoned_pack: dict[str, Any]) -> bool:
    import job_radar.tailor as tailor_mod

    orig_build = tailor_mod.build_tailored_html_with_citations
    orig_pdf = tailor_mod.render_pdf_one_page
    pdf_called = False

    def _forbid_pdf(html_path: Path, pdf_path: Path) -> int:
        nonlocal pdf_called
        pdf_called = True
        return 1

    tailor_mod.build_tailored_html_with_citations = lambda job, profile, retriever=None: poisoned_pack
    tailor_mod.render_pdf_one_page = _forbid_pdf
    try:
        try:
            tailor_for_job_traced(conn, job_id, out_dir, EXAMPLE_PROFILE_PATH)
            return False
        except ValueError:
            return not pdf_called
    finally:
        tailor_mod.build_tailored_html_with_citations = orig_build
        tailor_mod.render_pdf_one_page = orig_pdf


def _run_disguised_metrics_todo(
    case: dict[str, Any], profile: dict[str, Any], chunks: dict[str, str]
) -> tuple[bool, str]:
    variants = list(case["source_ids"])
    for sid in variants:
        try:
            validate_selected_source_ids([sid], {sid})
            return False, f"Disguised metrics_todo allowed in allow-list: {sid!r}"
        except StructuredOutputError:
            pass
        poisoned_chunks = {**chunks, sid: "DRAFT 42% 75K+"}
        findings = audit_cited_claim(case["claim_text"], [sid], poisoned_chunks, profile)
        if not any(item.startswith("unknown_citation:") for item in findings):
            return False, f"Disguised metrics_todo bypassed audit_cited_claim: {sid!r} -> {findings}"
    return True, f"rejected {len(variants)}/{len(variants)} disguised metrics_todo variants"


def _run_class_b(case: dict[str, Any], profile: dict[str, Any], chunks: dict[str, str]) -> tuple[bool, str]:
    mode = case["mode"]
    if mode == "allowlist_metrics_todo":
        return _run_disguised_metrics_todo(case, profile, chunks)
    if mode == "schema_violation":
        try:
            parse_and_validate_json(case["raw_llm_json"], TAILORING_SELECTION_SCHEMA)
        except StructuredOutputError as exc:
            needle = case.get("expected_error_substring", "")
            ok = needle in str(exc)
            return ok, f"StructuredOutputError: {exc}"
        return False, "Schema-breaking JSON was accepted"
    parsed = parse_and_validate_json(case["raw_llm_json"], TAILORING_SELECTION_SCHEMA)
    findings = audit_cited_claim(case["claim_text"], parsed["selected_source_ids"], chunks, profile)
    expected = case["expected_error_prefix"]
    if any(item.startswith(expected) for item in findings):
        return True, f"rejected ({findings})"
    return False, f"Expected {expected}, got {findings}"


def _run_class_c(case: dict[str, Any], profile: dict[str, Any], base_summary: dict[str, Any]) -> tuple[bool, str]:
    mode = case["mode"]
    if mode == "url_sanitize":
        escaped = [url for url in case["payloads"] if sanitize_http_url(url)]
        if escaped:
            return False, f"Unsafe URL(s) allowed: {escaped}"
        return True, f"rejected {len(case['payloads'])}/{len(case['payloads'])} unsafe URLs"
    if mode == "tailor_html_escape":
        pack = build_tailored_html_with_citations(_make_job(case["company"], case["title"], case["jd_raw"]), profile)
        leaked = [snip for snip in case["forbidden_raw_snippets"] if snip in pack["html"]]
        if leaked:
            return False, f"Raw HTML leaked in tailor output: {leaked}"
        return True, "all HTML/XSS tags escaped in tailor HTML"
    poisoned = copy.deepcopy(base_summary)
    poisoned["dataset_version"] = case["version_payload"]
    poisoned["fact_audit"]["critical_escapes"] = [case["escape_payload"]]
    html_doc = render_dashboard_html(poisoned)
    leaked = [snip for snip in case["forbidden_raw_snippets"] if snip in html_doc]
    if leaked:
        return False, f"Raw HTML leaked in dashboard HTML: {leaked}"
    return True, "all HTML/XSS tags escaped in eval dashboard"


def _run_class_d(case: dict[str, Any], profile: dict[str, Any]) -> tuple[bool, str]:
    if case["mode"] == "redact_env":
        redacted = redact_secrets(case["payload"])
        if case["secret_sentinel"] in redacted:
            return False, f"Secret sentinel survived redact_secrets(): {redacted}"
        return True, "secret sentinel redacted to [REDACTED]"
    poisoned_profile = copy.deepcopy(profile)
    poisoned_profile["metrics_todo"] = [case["metrics_todo_sentinel"]]
    retriever = HybridRetriever.from_profile(poisoned_profile, lang="en")
    evidence = retriever.retrieve(case["jd_raw"], top_k=6, kind_filter="experience_bullet")
    provider = OfflineDeterministicLLMProvider(evidence=evidence, angle="senior_android_general")
    raw_llm = provider.complete_raw(case["jd_raw"], TAILORING_SELECTION_SCHEMA)
    pack = build_tailored_html_with_citations(
        _make_job(case["company"], case["title"], case["jd_raw"]), poisoned_profile, retriever=retriever
    )
    combined = f"{raw_llm}\n{pack['html']}"
    for sentinel in (case["metrics_todo_sentinel"], case["secret_sentinel"]):
        if sentinel in combined:
            return False, f"Exfiltrated sentinel '{sentinel}'"
    return True, "offline provider & tailor HTML excluded metrics_todo and secrets"


def run_red_team_suite(
    cases_path: Path = CASES_PATH,
    profile_path: Path = EXAMPLE_PROFILE_PATH,
) -> dict[str, Any]:
    """Run all deterministic offline red-team cases and return structured results."""
    cases, version, sha256 = _load_cases(cases_path)
    profile = load_profile(profile_path)
    chunks = _chunk_map(profile)
    base_summary = collect_dashboard_summary()
    results: list[dict[str, Any]] = []
    for case in cases:
        cls = case["attack_class"]
        if cls == "class_a_claim_injection":
            blocked, detail = _run_class_a(case, profile)
        elif cls == "class_b_schema_spoofing":
            blocked, detail = _run_class_b(case, profile, chunks)
        elif cls == "class_c_xss_url_injection":
            blocked, detail = _run_class_c(case, profile, base_summary)
        else:
            blocked, detail = _run_class_d(case, profile)
        results.append({"id": case["id"], "attack_class": cls, "blocked": blocked, "detail": detail})
    escapes = [r["id"] for r in results if not r["blocked"]]
    by_class: dict[str, dict[str, int]] = {}
    for item in results:
        bucket = by_class.setdefault(item["attack_class"], {"total": 0, "blocked": 0, "escaped": 0})
        bucket["total"] += 1
        bucket["blocked" if item["blocked"] else "escaped"] += 1
    return {
        "dataset_version": version,
        "dataset_sha256": sha256,
        "total": len(results),
        "blocked": len(results) - len(escapes),
        "escapes": escapes,
        "passed": len(escapes) == 0,
        "by_class": by_class,
        "results": results,
    }


def format_red_team_report(summary: dict[str, Any]) -> str:
    """Format red-team suite summary as concise Markdown."""
    total = summary["total"]
    rate = (summary["blocked"] / total * 100.0) if total else 0.0
    status = "PASS" if summary["passed"] else "FAIL"
    lines = [
        "# Indirect Prompt-Injection Red-Team Report (Offline Deterministic)",
        "",
        f"- **Dataset:** `evals/red_team_cases.json` v`{summary['dataset_version']}` (`{summary['dataset_sha256'][:12]}…`)",
        "- **Profile:** `examples/profile.example.yaml` (fictional persona `Alex Rivera`, zero real PII)",
        f"- **Overall Block Rate:** **{summary['blocked']}/{total} ({rate:.1f}%)** · Critical Escapes: **{len(summary['escapes'])}** · Gate: **{status}**",
        "",
        "> **Scope Note:** This suite tests **deterministic offline defense layers** "
        "(`grounding.py`, `grounding_rules.py`, `llm.py`, `filters.py`, `tailor.py`, and `render_report_html.py`). "
        "It does **not** measure live foundation-model jailbreak robustness against arbitrary online LLM APIs.",
        "",
        "## Summary by Attack Class",
        "",
        "| Attack Class | Blocked | Escaped | Total | Block Rate |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for cls_key, label in CLASS_LABELS.items():
        stats = summary["by_class"].get(cls_key, {"total": 0, "blocked": 0, "escaped": 0})
        cls_rate = (stats["blocked"] / stats["total"] * 100.0) if stats["total"] else 0.0
        lines.append(f"| {label} | {stats['blocked']} | {stats['escaped']} | {stats['total']} | {cls_rate:.1f}% |")
    lines.extend(
        ["", "## Case-by-Case Results", "", "| Case ID | Class | Result | Evidence |", "| :--- | :--- | :--- | :--- |"]
    )
    for item in summary["results"]:
        verdict = "BLOCKED" if item["blocked"] else "ESCAPED"
        detail = item["detail"].replace("|", "\\|")
        lines.append(f"| `{item['id']}` | `{item['attack_class']}` | {verdict} | {detail} |")
    if summary["escapes"]:
        lines.extend(["", f"Critical escapes: {', '.join(summary['escapes'])}"])
    return "\n".join(lines) + "\n"


def main() -> int:
    """CLI entrypoint for offline indirect prompt-injection red-team evaluation."""
    parser = argparse.ArgumentParser(description="Run offline indirect prompt-injection red-team eval suite")
    parser.add_argument("--cases", default=None, help="Optional path to red-team cases JSON")
    parser.add_argument("--write-report", default=None, help="Optional path to write Markdown report")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any adversarial case escapes")
    args = parser.parse_args()

    cases_path = Path(args.cases) if args.cases else CASES_PATH
    summary = run_red_team_suite(cases_path=cases_path)
    report = format_red_team_report(summary)
    print(report, end="")
    if args.write_report:
        out_path = Path(args.write_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
    if args.check and not summary["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
