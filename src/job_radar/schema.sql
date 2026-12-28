PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS companies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    domain TEXT UNIQUE,
    segment TEXT CHECK(segment IN ('US_EU_PRODUCT', 'INTL_AGENCY', 'BR_FINTECH', 'BR_CONSULTORIA')),
    ats_provider TEXT,
    ats_board_token TEXT,
    target_tier INTEGER DEFAULT 2 CHECK(target_tier BETWEEN 1 AND 3),
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id INTEGER REFERENCES companies(id),
    company_name TEXT,
    dedup_hash TEXT UNIQUE NOT NULL,
    external_job_id TEXT,
    title TEXT NOT NULL,
    apply_url TEXT NOT NULL,
    source_channel TEXT NOT NULL,
    geo_bucket TEXT NOT NULL,
    salary_min_usd INTEGER,
    salary_max_usd INTEGER,
    fit_score INTEGER,
    keyword_overlap_pct REAL,
    hard_blockers TEXT,
    jd_raw TEXT,
    posted_at TEXT,
    discovered_at TEXT DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'NEW' CHECK(status IN ('NEW', 'DISCARDED', 'QUEUED', 'APPLIED', 'EXPIRED'))
);

CREATE TABLE IF NOT EXISTS resume_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER REFERENCES jobs(id),
    profile_angle TEXT NOT NULL,
    selected_bullet_ids TEXT NOT NULL,
    keyword_overlap_pct REAL,
    fact_audit_passed INTEGER NOT NULL CHECK(fact_audit_passed IN (0, 1)),
    pdf_path TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS contacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id INTEGER REFERENCES companies(id),
    full_name TEXT NOT NULL,
    role_title TEXT,
    persona TEXT CHECK(persona IN ('HIRING_MANAGER', 'TECH_RECRUITER', 'PEER_REFERRER')),
    linkedin_url TEXT,
    email TEXT,
    email_verified INTEGER DEFAULT 0,
    enrichment_source TEXT,
    connection_status TEXT DEFAULT 'NONE' CHECK(connection_status IN ('NONE', 'SENT', 'ACCEPTED', 'WITHDRAWN'))
);

CREATE TABLE IF NOT EXISTS applications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER REFERENCES jobs(id),
    resume_version_id INTEGER REFERENCES resume_versions(id),
    entry_channel TEXT NOT NULL CHECK(entry_channel IN ('ATS_DIRECT', 'EASY_APPLY', 'OUTBOUND_BYPASS', 'REFERRAL')),
    submitted_at TEXT NOT NULL,
    speed_to_apply_hours REAL,
    stage TEXT DEFAULT 'APPLIED' CHECK(stage IN (
        'APPLIED', 'SCREEN_INVITE', 'RECRUITER_SCREEN', 'TECH_CHALLENGE',
        'TECH_INTERVIEW', 'SYSTEM_DESIGN', 'HM_FINAL', 'OFFER', 'REJECTED', 'GHOSTED', 'WITHDRAWN'
    )),
    comp_asked_text TEXT,
    rejection_stage TEXT,
    rejection_reason TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS outreach_touches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contact_id INTEGER REFERENCES contacts(id),
    job_id INTEGER REFERENCES jobs(id),
    channel TEXT CHECK(channel IN ('EMAIL', 'LINKEDIN_DM', 'LINKEDIN_NOTE')),
    touch_number INTEGER NOT NULL,
    template_variant TEXT,
    sent_at TEXT DEFAULT CURRENT_TIMESTAMP,
    replied_at TEXT,
    reply_sentiment TEXT CHECK(reply_sentiment IN ('POSITIVE', 'NEUTRAL_REDIRECT', 'NEGATIVE', 'BOUNCE', 'OOO')),
    auto_paused INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS interviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER REFERENCES applications(id),
    round_name TEXT NOT NULL,
    scheduled_at TEXT NOT NULL,
    interviewer_names TEXT,
    dossier_md_path TEXT,
    questions_asked TEXT,
    self_score INTEGER CHECK(self_score BETWEEN 1 AND 5),
    outcome TEXT CHECK(outcome IN ('PENDING', 'PASSED', 'FAILED'))
);
