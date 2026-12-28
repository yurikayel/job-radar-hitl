"""Automated interview preparation dossier generator anchored in profile.yaml."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .db import get_job_by_id
from .filters import detect_contract_and_modality, sanitize_http_url
from .tailor import load_profile, slugify

DEFAULT_TECH_PROBES = [
    "GraphQL",
    "Apollo",
    "RxJava",
    "Koin",
    "Dagger",
    "Bitrise",
    "Fastlane",
    "Compose Multiplatform",
    "SQLDelight",
    "Datadog",
    "Crashlytics",
    "Appium",
]

DEFAULT_TECH_QUESTIONS = [
    "How do you design module boundaries and public interface contracts for an Android SDK shared across teams?",
    "Which mechanisms keep Jetpack Compose recompositions stable and isolate UI state via StateFlow?",
    "How do you implement offline-first persistence (Room) and idempotent sync retries after network loss?",
    "How do you structure fast JVM unit tests (JUnit) separately from instrumented UI tests (Espresso)?",
    "Which mobile security controls matter most in payment apps (Keystore, certificate pinning, R8/ProGuard)?",
    "When is Kotlin Multiplatform (KMP) justified for shared business logic versus separate native implementations?",
    "How do you integrate AI-assisted coding workflows without degrading architecture or test coverage?",
    "Describe a production incident you owned and how you handled diagnosis, mitigation, and regression prevention.",
]


def extract_skill_match(jd: str, profile: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Compare JD requirements against verified skills in profile.yaml."""
    jd_low = jd.lower()
    skills = profile.get("skills", {})
    matched: list[str] = []
    for group in skills.values():
        for skill in group:
            base = re.sub(r"\s*\([^)]*\)", "", skill).strip()
            if base.lower() in jd_low and skill not in matched:
                matched.append(skill)

    probes = profile.get("watchout_probes", DEFAULT_TECH_PROBES)
    profile_blob = json.dumps(skills, ensure_ascii=False).lower()
    watchouts = [p for p in probes if p.lower() in jd_low and p.lower() not in profile_blob]
    return matched, watchouts


def _build_star_stories(profile: dict[str, Any]) -> list[str]:
    configured = profile.get("star_stories")
    if configured:
        return [f"{idx}. {story}" for idx, story in enumerate(configured, 1)]
    stories: list[str] = []
    for idx, exp in enumerate(profile.get("experiences", [])[:5], 1):
        bullets = exp.get("bullets", [])
        highlight = bullets[0].get("text_en", "") if bullets else ""
        stories.append(f"{idx}. **{exp.get('company', 'Experience')}:** {highlight}")
    return stories


def _build_tech_questions(jd: str, profile: dict[str, Any]) -> list[str]:
    questions = list(profile.get("interview_questions") or DEFAULT_TECH_QUESTIONS)
    if questions and ("pos" in jd.lower() or "payment" in jd.lower()):
        questions[0] = "How would you abstract multiple payment terminals or adapters behind a clean core domain layer?"
    return questions


def _format_contract_line(title: str, jd: str, location: str) -> str:
    profile = detect_contract_and_modality(title, jd, location)
    parts: list[str] = []
    if profile.contract_models:
        parts.append(", ".join(profile.contract_models))
    if profile.work_modes:
        parts.append(", ".join(profile.work_modes))
    if profile.overlap_signals:
        parts.append(", ".join(profile.overlap_signals))
    return " · ".join(parts) if parts else "Unspecified"


def _format_dossier_markdown(
    job: dict[str, Any],
    profile: dict[str, Any],
    matched: list[str],
    watchouts: list[str],
) -> str:
    jd = job.get("jd_raw") or ""
    blockers = json.loads(job.get("hard_blockers") or "[]")
    contract_summary = _format_contract_line(job.get("title") or "", jd, job.get("location") or "")
    candidate_name = profile["identity"]["name"]
    safe_url = sanitize_http_url(job.get("apply_url")) or "—"
    lines = [
        f"# Interview Dossier — {job['company']} · {job['title']}",
        "",
        f"- **Job ID:** `{job['id']}` · **Geo:** `{job['geo_bucket']}` · **Score:** `{job['fit_score']}`",
        f"- **Contract / Modality:** {contract_summary}",
        f"- **Detected blockers:** {', '.join(blockers) if blockers else 'None'}",
        f"- **URL:** {safe_url}",
        "",
        "## 1. Skill Alignment",
        f"- **Verified skills in JD:** {', '.join(matched) if matched else 'Review JD manually'}",
        f"- **Watchouts / outside base profile:** {', '.join(watchouts) if watchouts else 'No explicit gaps'}",
        "",
        "## 2. STAR Stories (100% Factual)",
        *[f"- {story}" for story in _build_star_stories(profile)],
        "",
        "## 3. Likely Technical Questions",
        *[f"{i}. {q}" for i, q in enumerate(_build_tech_questions(jd, profile), 1)],
        "",
        "## 4. Strategic Questions for the Engineering Manager",
        "1. What is the main bottleneck in the mobile architecture today (modularization, build time, or test flakiness)?",
        "2. How does the team balance feature delivery, reliability, and technical debt?",
        "3. Which concrete outcomes define success in the first 90 days?",
        "",
        "## 5. Post-Interview Follow-up (<24h)",
        "```text",
        f"Hi [Interviewer Name], thank you for speaking about {job['title']} at {job['company']}.",
        "I especially enjoyed discussing [specific architecture or product topic].",
        "Looking forward to the next steps!",
        f"Best, {candidate_name}",
        "```",
        "",
    ]
    return "\n".join(lines)


def generate_interview_dossier(
    conn: Any,
    job_id: int,
    output_root: Path,
    profile_path: Path | None = None,
) -> Path:
    """Create a structured Markdown interview dossier for job_id."""
    job = get_job_by_id(conn, job_id)
    if not job:
        raise ValueError(f"Job ID {job_id} not found")
    profile = load_profile(profile_path)
    matched, watchouts = extract_skill_match(job.get("jd_raw") or "", profile)

    slug = slugify(f"{job['company']}_{job['id']}")
    out_dir = output_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"dossier_{slug}.md"
    out_path.write_text(_format_dossier_markdown(job, profile, matched, watchouts), encoding="utf-8")
    return out_path
