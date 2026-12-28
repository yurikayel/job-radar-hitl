"""SQLite persistence, schema migrations, and funnel telemetry queries."""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path
from typing import Any

import yaml

from .filters import make_dedup_hash


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path, schema_path: Path) -> None:
    """Initialize all CRM tables and migrate missing columns safely."""
    schema_sql = schema_path.read_text(encoding="utf-8")
    with connect(db_path) as conn:
        conn.executescript(schema_sql)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "company_name" not in cols:
            conn.execute("ALTER TABLE jobs ADD COLUMN company_name TEXT")
            conn.commit()


def seed_companies(conn: sqlite3.Connection, seed_path: Path) -> int:
    """Insert companies idempotently from a YAML seed file."""
    payload = yaml.safe_load(seed_path.read_text(encoding="utf-8")) or {}
    inserted = 0
    for company in payload.get("companies", []):
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO companies (name, domain, segment, ats_provider, ats_board_token, target_tier)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                company["name"],
                company.get("domain"),
                company.get("segment"),
                company.get("ats_provider"),
                company.get("ats_board_token"),
                int(company.get("target_tier", 2)),
            ),
        )
        inserted += cur.rowcount
    conn.commit()
    return inserted


def _find_company_id(conn: sqlite3.Connection, company_name: str, board_token: str | None) -> int | None:
    if board_token:
        row = conn.execute("SELECT id FROM companies WHERE ats_board_token = ? LIMIT 1", (board_token,)).fetchone()
        if row:
            return int(row["id"])
    row = conn.execute(
        "SELECT id FROM companies WHERE LOWER(name) = LOWER(?) LIMIT 1",
        (company_name.strip(),),
    ).fetchone()
    return int(row["id"]) if row else None


def _update_existing_job(
    conn: sqlite3.Connection,
    job_id: int,
    company_id: int | None,
    job: dict[str, Any],
) -> None:
    blockers_json = json.dumps(job.get("hard_blockers") or [], ensure_ascii=False)
    conn.execute(
        """
        UPDATE jobs SET
            company_id = COALESCE(company_id, ?),
            company_name = COALESCE(NULLIF(?, ''), company_name),
            fit_score = ?, keyword_overlap_pct = ?, hard_blockers = ?, geo_bucket = ?,
            source_channel = CASE WHEN source_channel = 'direct_ats' THEN 'direct_ats' ELSE ? END,
            apply_url = CASE WHEN source_channel = 'direct_ats' THEN apply_url ELSE ? END
        WHERE id = ?
        """,
        (
            company_id,
            job.get("company", "").strip(),
            job.get("fit_score"),
            job.get("keyword_overlap_pct"),
            blockers_json,
            job["geo_bucket"],
            job["source_channel"],
            job["apply_url"],
            job_id,
        ),
    )


def _insert_new_job(conn: sqlite3.Connection, company_id: int | None, job: dict[str, Any]) -> int:
    blockers_json = json.dumps(job.get("hard_blockers") or [], ensure_ascii=False)
    cur = conn.execute(
        """
        INSERT INTO jobs (
            company_id, company_name, dedup_hash, external_job_id, title, apply_url, source_channel,
            geo_bucket, salary_min_usd, salary_max_usd, fit_score, keyword_overlap_pct,
            hard_blockers, jd_raw, posted_at, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            company_id,
            job.get("company", "").strip(),
            job["dedup_hash"],
            job.get("external_job_id"),
            job["title"],
            job["apply_url"],
            job["source_channel"],
            job["geo_bucket"],
            job.get("salary_min_usd"),
            job.get("salary_max_usd"),
            job.get("fit_score"),
            job.get("keyword_overlap_pct"),
            blockers_json,
            job.get("jd_raw", "")[:8000],
            job.get("posted_at"),
            job.get("status", "NEW"),
        ),
    )
    return _require_row_id(cur.lastrowid)


def _require_row_id(lastrowid: int | None) -> int:
    if lastrowid is None:
        raise RuntimeError("SQLite insert did not return a row ID.")
    return int(lastrowid)


def upsert_job(conn: sqlite3.Connection, job: dict[str, Any]) -> tuple[int, bool]:
    """Insert a new job or update score/company while preserving direct_ats priority."""
    existing = conn.execute("SELECT id FROM jobs WHERE dedup_hash = ?", (job["dedup_hash"],)).fetchone()
    company_id = _find_company_id(conn, job.get("company", "").strip(), job.get("board_token"))
    if existing:
        job_id = int(existing["id"])
        _update_existing_job(conn, job_id, company_id, job)
        conn.commit()
        return job_id, False

    job_id = _insert_new_job(conn, company_id, job)
    conn.commit()
    return job_id, True


def _seed_single_application(conn: sqlite3.Connection, record: dict[str, Any]) -> int:
    d_hash = make_dedup_hash(record["company"], record["title"])
    job_id, _ = upsert_job(conn, {**record, "dedup_hash": d_hash})
    conn.execute("UPDATE jobs SET status = ? WHERE id = ?", (record.get("status", "QUEUED"), job_id))
    meta = {
        "angle": record.get("angle", "tailored"),
        "bullets": record.get("bullets", []),
        "overlap": float(record.get("overlap", 0.0)),
        "passed": bool(record.get("passed", True)),
        "pdf": record.get("pdf_path", ""),
    }
    rv_id = record_resume_version(conn, job_id, meta)
    stage = record.get("stage")
    if stage and not conn.execute("SELECT id FROM applications WHERE job_id = ?", (job_id,)).fetchone():
        conn.execute(
            "INSERT INTO applications (job_id, resume_version_id, entry_channel, submitted_at, stage) "
            "VALUES (?, ?, ?, ?, ?)",
            (job_id, rv_id, record.get("entry_channel", "ATS_DIRECT"), record.get("submitted_at", ""), stage),
        )
        return 1
    return 0


def seed_applications(conn: sqlite3.Connection, records: list[dict[str, Any]] | None = None) -> int:
    """Register optional user-supplied baseline applications idempotently."""
    if not records:
        return 0
    created = sum(_seed_single_application(conn, rec) for rec in records)
    conn.commit()
    return created


def record_resume_version(conn: sqlite3.Connection, job_id: int, meta: dict[str, Any]) -> int:
    """Persist a tailored resume version idempotently by job_id and pdf_path."""
    existing = conn.execute(
        "SELECT id FROM resume_versions WHERE job_id = ? AND pdf_path = ? LIMIT 1",
        (job_id, meta["pdf"]),
    ).fetchone()
    if existing:
        return int(existing["id"])
    cur = conn.execute(
        """
        INSERT INTO resume_versions (job_id, profile_angle, selected_bullet_ids, keyword_overlap_pct, fact_audit_passed, pdf_path)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            job_id,
            meta["angle"],
            json.dumps(meta.get("bullets") or []),
            float(meta.get("overlap", 0.0)),
            1 if meta.get("passed", True) else 0,
            meta["pdf"],
        ),
    )
    conn.commit()
    return _require_row_id(cur.lastrowid)


def get_job_by_id(conn: sqlite3.Connection, job_id: int) -> dict[str, Any] | None:
    """Fetch a single job joined with resolved company metadata."""
    row = conn.execute(
        """
        SELECT j.*, COALESCE(c.name, NULLIF(j.company_name, ''), j.source_channel) AS company,
               c.domain AS company_domain, c.segment AS company_segment
        FROM jobs j
        LEFT JOIN companies c ON j.company_id = c.id
        WHERE j.id = ?
        """,
        (job_id,),
    ).fetchone()
    return dict(row) if row else None


def track_application(
    conn: sqlite3.Connection,
    job_id: int,
    stage: str,
    channel: str = "ATS_DIRECT",
    comp_asked: str | None = None,
) -> int:
    """Create or update an application stage and sync jobs.status."""
    now_iso = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    rv = conn.execute("SELECT id FROM resume_versions WHERE job_id = ? ORDER BY id DESC LIMIT 1", (job_id,)).fetchone()
    existing = conn.execute("SELECT id FROM applications WHERE job_id = ? LIMIT 1", (job_id,)).fetchone()
    if existing:
        conn.execute(
            "UPDATE applications SET stage = ?, entry_channel = ?, "
            "comp_asked_text = COALESCE(?, comp_asked_text), updated_at = ? WHERE id = ?",
            (stage, channel, comp_asked, now_iso, int(existing["id"])),
        )
        app_id = int(existing["id"])
    else:
        cur = conn.execute(
            "INSERT INTO applications (job_id, resume_version_id, entry_channel, submitted_at, stage, comp_asked_text) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (job_id, int(rv["id"]) if rv else None, channel, now_iso, stage, comp_asked),
        )
        app_id = _require_row_id(cur.lastrowid)
    conn.execute("UPDATE jobs SET status = 'APPLIED' WHERE id = ?", (job_id,))
    conn.commit()
    return app_id


def get_funnel_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    """Return aggregated counts for companies, jobs by status/geo, and applications."""
    companies_count = conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
    jobs_total = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    by_status = {
        r["status"]: r["cnt"]
        for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status").fetchall()
    }
    by_geo = {
        r["geo_bucket"]: r["cnt"]
        for r in conn.execute("SELECT geo_bucket, COUNT(*) AS cnt FROM jobs GROUP BY geo_bucket").fetchall()
    }
    apps_total = conn.execute("SELECT COUNT(*) FROM applications").fetchone()[0]
    return {
        "companies": companies_count,
        "jobs_total": jobs_total,
        "by_status": by_status,
        "by_geo": by_geo,
        "applications": apps_total,
    }


def get_weekly_funnel_metrics(conn: sqlite3.Connection) -> dict[str, Any]:
    """Compute last-7-day channel activity, stage counts, and weekly target gaps."""
    cutoff = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=7)).isoformat(timespec="seconds")
    apps_by_channel = {
        r["entry_channel"]: r["cnt"]
        for r in conn.execute(
            "SELECT entry_channel, COUNT(*) AS cnt FROM applications WHERE submitted_at >= ? GROUP BY entry_channel",
            (cutoff,),
        ).fetchall()
    }
    apps_by_stage = {
        r["stage"]: r["cnt"]
        for r in conn.execute("SELECT stage, COUNT(*) AS cnt FROM applications GROUP BY stage").fetchall()
    }
    outreach_7d = conn.execute("SELECT COUNT(*) FROM outreach_touches WHERE sent_at >= ?", (cutoff,)).fetchone()[0]
    resumes_built = conn.execute("SELECT COUNT(*) FROM resume_versions").fetchone()[0]
    return {
        "apps_7d_by_channel": apps_by_channel,
        "apps_by_stage": apps_by_stage,
        "outreach_7d": outreach_7d,
        "resumes_built": resumes_built,
        "weekly_targets": {"ATS_DIRECT": 12, "OUTBOUND": 10, "REFERRAL": 2},
    }


def get_top_jobs(conn: sqlite3.Connection, min_score: int = 55, limit: int = 25) -> list[dict[str, Any]]:
    """Query top scored jobs joined with resolved company metadata."""
    rows = conn.execute(
        """
        SELECT j.id, COALESCE(c.name, NULLIF(j.company_name, ''), j.source_channel) AS company,
               j.title, j.geo_bucket, j.fit_score, j.keyword_overlap_pct, j.hard_blockers,
               j.source_channel, j.status, j.posted_at, j.apply_url
        FROM jobs j
        LEFT JOIN companies c ON j.company_id = c.id
        WHERE j.fit_score >= ?
        ORDER BY j.fit_score DESC, j.discovered_at DESC
        LIMIT ?
        """,
        (min_score, limit),
    ).fetchall()
    return [dict(r) for r in rows]
