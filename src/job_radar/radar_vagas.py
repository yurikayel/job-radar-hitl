"""CLI entrypoint for initializing, scanning, tailoring, outbound, dossiers, and CRM telemetry."""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import logging
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import yaml

from .db import (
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
from .doctor import format_doctor_json, format_doctor_report, run_doctor_checks
from .dossier import generate_interview_dossier
from .fetchers import FetchReport, fetch_all_sources, fetch_all_sources_report
from .filters import evaluate_job, make_dedup_hash, sanitize_http_url
from .llm import redact_secrets
from .outreach import generate_outreach_pack
from .tailor import resolve_profile_path, tailor_for_job_traced
from .telemetry import load_spans_jsonl, resolve_required_stages, summarize_spans, validate_spans

PKG_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
REPO_ROOT = PKG_DIR.parents[1]
SCHEMA_PATH = PKG_DIR / "schema.sql"
EXAMPLE_SEED_PATH = REPO_ROOT / "examples" / "seed_companies.example.yaml"
LOCAL_SEED_PATH = REPO_ROOT / "seed_companies.local.yaml"
ELIGIBLE_BUCKETS = {"BR_ELIGIBLE", "INTL_ELIGIBLE", "AMBIGUOUS_REMOTE_REVIEW"}


def resolve_seed_path(explicit_path: Path | None = None) -> Path:
    """Resolve seed companies YAML via explicit arg, env var, local gitignored file, or example."""
    if explicit_path is not None:
        return explicit_path
    env_path = os.environ.get("JOB_RADAR_SEED_FILE")
    if env_path:
        return Path(env_path)
    if LOCAL_SEED_PATH.exists():
        return LOCAL_SEED_PATH
    return EXAMPLE_SEED_PATH


def _data_dir() -> Path:
    return Path(os.environ.get("JOB_RADAR_DATA_DIR", "data"))


def _db_path() -> Path:
    return _data_dir() / "jobs.db"


def _digest_path() -> Path:
    return _data_dir() / "digest_today.md"


def _output_dir() -> Path:
    return _data_dir() / "applications"


def cmd_init(seed_path: Path | None = None) -> None:
    """Initialize/migrate SQLite schema and seed target companies."""
    db_file = _db_path()
    resolved_seed = resolve_seed_path(seed_path)
    init_db(db_file, SCHEMA_PATH)
    with connect(db_file) as conn:
        added_companies = seed_companies(conn, resolved_seed)
        added_apps = seed_applications(conn)
        summary = get_funnel_summary(conn)
    print(
        f"DB ready at {db_file} (seed={resolved_seed.name}) | Companies={summary['companies']} (+{added_companies}) | "
        f"Jobs={summary['jobs_total']} | Applications={summary['applications']} (+{added_apps})"
    )


def _score_raw_item(item: dict[str, Any], min_score: int) -> dict[str, Any] | None:
    title = item.get("title", "")
    desc = item.get("jd_raw", "")
    loc = item.get("location", "")
    scored = evaluate_job(title, desc, loc, bool(item.get("is_remote")))
    if scored.geo_bucket not in ELIGIBLE_BUCKETS:
        return None
    return {
        **item,
        "dedup_hash": make_dedup_hash(item.get("company", ""), title),
        "geo_bucket": scored.geo_bucket,
        "hard_blockers": list(scored.hard_blockers),
        "fit_score": scored.fit_score,
        "keyword_overlap_pct": scored.keyword_overlap_pct,
        "contract_flags": scored.contract_profile.to_dict(),
        "status": "NEW" if scored.fit_score >= min_score else "DISCARDED",
    }


def _process_raw_jobs(raw_jobs: list[dict[str, Any]], min_score: int) -> tuple[int, list[dict[str, Any]]]:
    new_count = 0
    kept: list[dict[str, Any]] = []
    with connect(_db_path()) as conn:
        for item in raw_jobs:
            record = _score_raw_item(item, min_score)
            if not record:
                continue
            _, is_new = upsert_job(conn, record)
            new_count += int(is_new)
            if record["fit_score"] >= min_score:
                kept.append(record)
    return new_count, kept


def _write_digest(min_score: int) -> list[dict[str, Any]]:
    with connect(_db_path()) as conn:
        top = get_top_jobs(conn, min_score=min_score, limit=40)
        summary = get_funnel_summary(conn)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Daily Job Radar — {now_str}",
        "",
        f"> Monitored companies: **{summary['companies']}** · CRM jobs: **{summary['jobs_total']}** · "
        f"Applications: **{summary['applications']}** · Min score: `fit_score >= {min_score}`",
        "",
        "| ID | Score | Overlap | Company | Title | Geo | Source | Posted | Status | Blockers | Link |",
        "|---:|---:|---:|---|---|---|---|---|---|---|---|",
    ]
    for job in top:
        blockers = ", ".join(json.loads(job.get("hard_blockers") or "[]")) or "—"
        comp = (job["company"] or "").replace("|", "/")
        title = (job["title"] or "").replace("|", "/")
        safe_url = sanitize_http_url(job.get("apply_url"))
        link_cell = f"[Apply]({safe_url})" if safe_url else "—"
        lines.append(
            f"| `{job['id']}` | **{job['fit_score']}** | {job['keyword_overlap_pct'] or 0}% | {comp} | "
            f"{title} | `{job['geo_bucket']}` | {job['source_channel']} | "
            f"{job['posted_at'] or '—'} | `{job['status']}` | {blockers} | {link_cell} |"
        )
    digest_file = _digest_path()
    digest_file.parent.mkdir(parents=True, exist_ok=True)
    digest_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return top


def _post_alert(client: httpx.Client, target: str, url: str, payload: dict[str, Any]) -> None:
    try:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Alert delivery failed (%s): %s", target, redact_secrets(str(exc)))


def _send_alerts(new_high_fit: list[dict[str, Any]]) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if not new_high_fit or (not (token and chat_id) and not discord_url):
        return
    msg_lines = ["Job Radar High-Fit Alerts:"]
    for job in new_high_fit[:8]:
        safe_url = sanitize_http_url(job.get("apply_url"))
        suffix = f" -> {safe_url}" if safe_url else ""
        msg_lines.append(f"- [{job['fit_score']}] {job['company']} — {job['title']} ({job['geo_bucket']}){suffix}")
    msg = "\n".join(msg_lines)
    with httpx.Client(timeout=10.0) as client:
        if token and chat_id:
            _post_alert(
                client,
                "telegram",
                f"https://api.telegram.org/bot{token}/sendMessage",
                {"chat_id": chat_id, "text": msg},
            )
        if discord_url:
            _post_alert(client, "discord", discord_url, {"content": msg[:1900]})


def _load_companies_readonly(seed_path: Path | None = None) -> list[dict[str, Any]]:
    db_file = _db_path()
    if db_file.exists() and db_file.is_file():
        uri = f"{db_file.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute("SELECT * FROM companies").fetchall()]
    resolved = resolve_seed_path(seed_path)
    payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    companies = payload.get("companies", []) if isinstance(payload, dict) else []
    return [dict(c) for c in companies if isinstance(c, dict)]


def _score_dry_run_counts(report: FetchReport, min_score: int) -> tuple[int, int]:
    eligible = [rec for item in report.jobs if (rec := _score_raw_item(item, min_score)) is not None]
    passing = [rec for rec in eligible if rec["fit_score"] >= min_score]
    high_fit = [rec for rec in passing if rec["fit_score"] >= 75]
    return len(passing), len(high_fit)


def _format_dry_run_report(report: FetchReport, min_score: int) -> str:
    passing, high_fit = _score_dry_run_counts(report, min_score)
    lines = ["=== Job Radar Scan (dry-run; no DB writes, no alerts) ==="]
    for result in report.results:
        if result.error is None:
            lines.append(f"  [OK  ] {result.source:<24}: fetched={len(result.jobs)}")
        else:
            err_kind = result.error_kind or "error"
            safe_err = redact_secrets(result.error)
            lines.append(f"  [FAIL] {result.source:<24}: fetched={len(result.jobs)} ({err_kind}, {safe_err})")
    lines.append(
        f"Summary: fetched={len(report.jobs)} | eligible={passing} | "
        f"high_fit={high_fit} | errors={len(report.errors)} | min_score={min_score}"
    )
    return "\n".join(lines)


def _format_dry_run_json(report: FetchReport, min_score: int) -> str:
    passing, high_fit = _score_dry_run_counts(report, min_score)
    payload = {
        "dry_run": True,
        "mode": "read_only",
        "sources": [
            {
                "error": redact_secrets(result.error) if result.error is not None else None,
                "error_kind": result.error_kind,
                "fetched": len(result.jobs),
                "source": redact_secrets(result.source),
                "status": "ok" if result.error is None else "fail",
                "status_code": result.status_code,
            }
            for result in report.results
        ],
        "summary": {
            "eligible": passing,
            "errors": len(report.errors),
            "fetched": len(report.jobs),
            "high_fit": high_fit,
            "min_score": min_score,
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False)


def cmd_scan(min_score: int, dry_run: bool = False, as_json: bool = False) -> None:
    """Poll configured public ATS and remote boards, update SQLite, and render digest."""
    if dry_run:
        companies = _load_companies_readonly()
        report = asyncio.run(fetch_all_sources_report(companies))
        print(_format_dry_run_json(report, min_score) if as_json else _format_dry_run_report(report, min_score))
        return
    cmd_init()
    with connect(_db_path()) as conn:
        companies = [dict(r) for r in conn.execute("SELECT * FROM companies").fetchall()]
    raw_jobs = asyncio.run(fetch_all_sources(companies))
    new_count, kept = _process_raw_jobs(raw_jobs, min_score)
    top = _write_digest(min_score)
    _send_alerts([j for j in kept if j["fit_score"] >= 75])
    print(
        f"Scan complete: fetched={len(raw_jobs)} | eligible={len(kept)} | "
        f"new={new_count} | digest={_digest_path()} ({len(top)} rows)"
    )


def _open_existing_readonly(db_file: Path) -> sqlite3.Connection:
    uri = f"{db_file.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _emit_db_error(message: str, as_json: bool) -> int:
    safe_msg = redact_secrets(message)
    if as_json:
        payload = {"error": safe_msg, "initialized": False, "mode": "read_only"}
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(safe_msg, file=sys.stderr)
    return 1


def _status_payload(summary: dict[str, Any], top: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "applications": summary["applications"],
        "by_geo": {redact_secrets(str(k)): v for k, v in summary["by_geo"].items()},
        "by_status": {redact_secrets(str(k)): v for k, v in summary["by_status"].items()},
        "companies": summary["companies"],
        "jobs_total": summary["jobs_total"],
        "mode": "read_only",
        "top_jobs": [
            {
                "company": redact_secrets(str(job["company"] or "")),
                "fit_score": job["fit_score"],
                "geo_bucket": job["geo_bucket"],
                "id": job["id"],
                "status": job["status"],
                "title": redact_secrets(str(job["title"] or "")),
            }
            for job in top
        ],
    }


def cmd_status(as_json: bool = False) -> int:
    """Print current CRM summary and top 10 tracked jobs."""
    db_file = _db_path()
    if not db_file.exists() or not db_file.is_file():
        return _emit_db_error("database not initialized (run `job-radar init`)", as_json)
    try:
        with closing(_open_existing_readonly(db_file)) as conn:
            summary = get_funnel_summary(conn)
            top = get_top_jobs(conn, min_score=0, limit=10)
    except (OSError, sqlite3.Error) as exc:
        return _emit_db_error(f"database unavailable ({type(exc).__name__})", as_json)
    if as_json:
        print(json.dumps(_status_payload(summary, top), indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    print(
        f"Companies: {summary['companies']} | Jobs: {summary['jobs_total']} | Applications: {summary['applications']}"
    )
    print(f"By status: {summary['by_status']} | By geo: {summary['by_geo']}")
    for job in top:
        print(
            f"  ID={job['id']} [{job['fit_score']}] ({job['status']}) {job['company']} — {job['title']} | {job['geo_bucket']}"
        )
    return 0


def cmd_funnel(as_json: bool = False) -> int:
    """Print weekly outbound pacing against target benchmarks."""
    db_file = _db_path()
    if not db_file.exists() or not db_file.is_file():
        return _emit_db_error("database not initialized (run `job-radar init`)", as_json)
    try:
        with closing(_open_existing_readonly(db_file)) as conn:
            metrics = get_weekly_funnel_metrics(conn)
            summary = get_funnel_summary(conn)
    except (OSError, sqlite3.Error) as exc:
        return _emit_db_error(f"database unavailable ({type(exc).__name__})", as_json)
    channels = metrics["apps_7d_by_channel"]
    targets = metrics["weekly_targets"]
    queued = summary["by_status"].get("NEW", 0) + summary["by_status"].get("QUEUED", 0)
    outbound = metrics["outreach_7d"] + channels.get("OUTBOUND_BYPASS", 0)
    if as_json:
        payload = {
            "apps_7d_by_channel": {redact_secrets(str(k)): v for k, v in channels.items()},
            "apps_by_stage": {redact_secrets(str(k)): v for k, v in metrics["apps_by_stage"].items()},
            "mode": "read_only",
            "outbound_7d": outbound,
            "outreach_7d": metrics["outreach_7d"],
            "queue": queued,
            "resumes_built": metrics["resumes_built"],
            "weekly_targets": targets,
        }
        print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    print("=== Weekly Funnel ===")
    print(f"  Direct ATS: {channels.get('ATS_DIRECT', 0)} / {targets['ATS_DIRECT']} wk")
    print(f"  Outbound: {outbound} / {targets['OUTBOUND']} wk")
    print(f"  Referrals: {channels.get('REFERRAL', 0)} / {targets['REFERRAL']} wk")
    print(f"  Resumes built: {metrics['resumes_built']} | Stages: {metrics['apps_by_stage']} | Queue: {queued}")
    return 0


def cmd_eval(
    markdown_out: str | None = None,
    json_out: str | None = None,
    cases: str | None = None,
    trace_out: str | None = None,
) -> int:
    """Run the deterministic evaluation harness via CLI and propagate its exit code."""
    script = REPO_ROOT / "evals" / "run_evals.py"
    if not script.exists():
        raise FileNotFoundError(f"Evaluation script not found at {script}")
    cmd = [sys.executable, str(script)]
    if markdown_out:
        cmd.extend(["--markdown-out", markdown_out])
    if json_out:
        cmd.extend(["--json-out", json_out])
    if cases:
        cmd.extend(["--cases", cases])
    if trace_out:
        cmd.extend(["--trace-out", trace_out])
    return subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode


def cmd_trace(
    trace_file: str,
    json_out: str | None = None,
    check: bool = False,
    require_stages: str | None = None,
) -> int:
    """Summarize structured JSONL trace spans and optionally enforce schema/stage gates."""
    try:
        spans = load_spans_jsonl(Path(trace_file))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if check:
        violations = validate_spans(spans, required_stages=resolve_required_stages(require_stages))
        if violations:
            print("\n".join(f"FAIL: {item}" for item in violations), file=sys.stderr)
            return 1
    summary = summarize_spans(spans)
    rendered = json.dumps(summary, indent=2, ensure_ascii=False)
    print(rendered)
    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


def cmd_doctor(profile_path: Path | None = None, seed_path: Path | None = None, as_json: bool = False) -> int:
    """Run read-only diagnostics for config, data dir, SQLite schema, and redacted env flags."""
    checks = run_doctor_checks(resolve_profile_path(profile_path), resolve_seed_path(seed_path), _data_dir())
    report, passed = format_doctor_json(checks) if as_json else format_doctor_report(checks)
    print(report)
    return 0 if passed else 1


def _dispatch_job_command(args: argparse.Namespace) -> None:
    profile = resolve_profile_path(Path(args.profile) if args.profile else None)
    with connect(_db_path()) as conn:
        if args.command == "tailor":
            trace_out = Path(args.trace_out) if args.trace_out else None
            result = tailor_for_job_traced(conn, args.job_id, _output_dir(), profile, trace_out=trace_out)
            print(json.dumps(result, ensure_ascii=False))
        elif args.command == "outreach":
            print("Outreach generated at:", generate_outreach_pack(conn, args.job_id, _output_dir(), profile))
        elif args.command == "dossier":
            print("Dossier generated at:", generate_interview_dossier(conn, args.job_id, _output_dir(), profile))
        elif args.command == "track":
            app_id = track_application(conn, args.job_id, args.stage, args.channel, args.comp)
            print("Application ID updated:", app_id)


def _add_job_subparsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    for name in ("tailor", "outreach", "dossier"):
        cmd = sub.add_parser(name, help=f"Generate {name} artifacts for job_id")
        cmd.add_argument("job_id", type=int)
        cmd.add_argument("--profile", default=None, help="Path to user profile YAML")
        if name == "tailor":
            cmd.add_argument("--trace-out", default=None, help="Optional path to export JSONL trace spans")
    trk = sub.add_parser("track", help="Update application stage in CRM")
    trk.add_argument("job_id", type=int)
    trk.add_argument("--stage", required=True)
    trk.add_argument("--channel", default="ATS_DIRECT")
    trk.add_argument("--comp", default=None)
    trk.add_argument("--profile", default=None)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local-first HITL job radar and factual resume engine")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Initialize/migrate local jobs.db")
    scan_p = sub.add_parser("scan", help="Scan public ATS boards and generate digest")
    scan_p.add_argument("--min-score", type=int, default=55)
    scan_p.add_argument(
        "--dry-run", action="store_true", help="Fetch and print FetchReport without DB writes or alerts"
    )
    scan_p.add_argument(
        "--json", action="store_true", help="Emit deterministic redacted JSON output (requires --dry-run)"
    )
    status_p = sub.add_parser("status", help="Show top 10 jobs and CRM summary")
    status_p.add_argument("--json", action="store_true", help="Emit deterministic redacted JSON output")
    funnel_p = sub.add_parser("funnel", help="Show weekly funnel metrics")
    funnel_p.add_argument("--json", action="store_true", help="Emit deterministic redacted JSON output")
    eval_p = sub.add_parser("eval", help="Run deterministic AI evaluation suite")
    eval_p.add_argument("--markdown-out", default=None, help="Optional path to write markdown report")
    eval_p.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    eval_p.add_argument("--cases", default=None, help="Optional path to evaluation cases JSON")
    eval_p.add_argument("--trace-out", default=None, help="Optional path to export JSONL trace spans")
    trace_p = sub.add_parser("trace", help="Summarize structured JSONL trace spans")
    trace_p.add_argument("trace_file", help="Path to JSONL trace file")
    trace_p.add_argument("--json-out", default=None, help="Optional path to write JSON summary")
    trace_p.add_argument(
        "--check", action="store_true", help="Fail non-zero on invalid schema, leaks, or missing stages"
    )
    trace_p.add_argument(
        "--require-stages", default=None, help="Required stage set: eval, pipeline, or comma-separated names"
    )
    doc_p = sub.add_parser("doctor", help="Run read-only health checks for config, DB, and env")
    doc_p.add_argument("--profile", default=None, help="Path to user profile YAML")
    doc_p.add_argument("--seed", default=None, help="Path to company seed YAML")
    doc_p.add_argument("--json", action="store_true", help="Emit deterministic redacted JSON output")
    _add_job_subparsers(sub)
    return parser


def main() -> None:
    """Dispatch CLI subcommands."""
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "init":
        cmd_init()
    elif args.command == "status":
        raise SystemExit(cmd_status(as_json=args.json))
    elif args.command == "funnel":
        raise SystemExit(cmd_funnel(as_json=args.json))
    elif args.command == "scan":
        if args.json and not args.dry_run:
            parser.error("--json is only supported with --dry-run for scan")
        cmd_scan(args.min_score, dry_run=args.dry_run, as_json=args.json)
    elif args.command == "eval":
        raise SystemExit(cmd_eval(args.markdown_out, args.json_out, args.cases, args.trace_out))
    elif args.command == "trace":
        raise SystemExit(
            cmd_trace(args.trace_file, args.json_out, check=args.check, require_stages=args.require_stages)
        )
    elif args.command == "doctor":
        profile = Path(args.profile) if args.profile else None
        seed = Path(args.seed) if args.seed else None
        raise SystemExit(cmd_doctor(profile, seed, as_json=args.json))
    else:
        _dispatch_job_command(args)


if __name__ == "__main__":
    main()
