"""Outbound targeting, LinkedIn boolean search URLs, and 3-touch factual cadences."""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Any

from .db import get_job_by_id
from .filters import sanitize_http_url
from .tailor import detect_language_and_angle, load_profile, slugify


def build_linkedin_search_urls(company: str) -> dict[str, str]:
    """Generate encoded LinkedIn People search URLs for HM, Recruiter, and Peer."""
    base = "https://www.linkedin.com/search/results/people/?keywords="
    queries = {
        "hiring_manager": f'"{company}" ("Engineering Manager" OR "Head of Mobile" OR "Mobile Lead" OR "Staff Android")',
        "tech_recruiter": f'"{company}" ("Technical Recruiter" OR "Tech Recruiter" OR "Talent Acquisition")',
        "peer_referral": f'"{company}" ("Android" OR "Mobile") ("Brazil" OR "LATAM" OR "Remote")',
    }
    return {k: base + urllib.parse.quote(q) for k, q in queries.items()}


def _clean_role(title: str) -> str:
    return re.sub(r"\[[^\]]+\]\s*", "", title).split(",")[0].strip()


def _profile_outreach_fields(profile: dict[str, Any], lang: str) -> dict[str, str]:
    ident = profile["identity"]
    blurb = profile.get("outreach_blurb", {})
    featured = profile.get("projects", {}).get("featured_repo", {})
    repo_url = featured.get("repo", ident.get("links", {}).get("github", ""))
    repo_name = featured.get("name", "portfolio project")
    summaries = profile.get("summary_angles_pt" if lang == "pt" else "summary_angles", {})
    fallback_intro = summaries.get("senior_android_general", "")
    return {
        "name": ident["name"],
        "linkedin": ident.get("links", {}).get("linkedin", ""),
        "github": ident.get("links", {}).get("github", ""),
        "repo_url": repo_url,
        "repo_name": repo_name,
        "subject_hook": blurb.get(f"subject_hook_{lang}", "Android engineering background"),
        "intro": blurb.get(f"intro_{lang}") or fallback_intro,
        "availability": blurb.get("availability_en", "Open to remote collaboration."),
        "dm_hook": blurb.get(f"dm_hook_{lang}") or fallback_intro,
        "referral_summary": blurb.get(f"referral_summary_{lang}") or fallback_intro,
    }


def _en_sequence(company: str, role: str, fields: dict[str, str]) -> dict[str, str]:
    subject = f"{role} — {fields['subject_hook']}"
    touch1 = (
        f"Subject: {subject}\n\nHi [First Name],\n\n"
        f"Just applied for the {role} role at {company}. {fields['intro']}\n\n"
        f"{fields['availability']} Open to a 15-minute chat if helpful?"
    )
    touch2 = (
        f"Subject: Re: {subject}\n\nHi [First Name], quick follow-up with a concrete code sample. "
        f"Here is my {fields['repo_name']} repository: {fields['repo_url']}\n\n"
        f"Happy to share a short walkthrough if useful.\n\nBest,\n{fields['name']}"
    )
    touch3 = (
        f"Subject: Re: {subject}\n\nHi [First Name], I know hiring pipelines get busy. "
        f"If another manager owns the {role} req at {company}, feel free to point me their way — "
        f"otherwise I will stay tuned through the portal.\n\nBest,\n{fields['name']}"
    )
    linkedin_dm = (
        f"Hi [First Name], thanks for connecting. I applied for the {role} role at {company} — "
        f"{fields['dm_hook']}. Happy to share context or my repo if you are hiring for this team."
    )
    referral = (
        f"Candidate: {fields['name']} | LinkedIn: {fields['linkedin']} | GitHub: {fields['github']}\n"
        f"Summary: {fields['referral_summary']}"
    )
    return {"touch1": touch1, "touch2": touch2, "touch3": touch3, "linkedin_dm": linkedin_dm, "referral": referral}


def _pt_sequence(company: str, role: str, fields: dict[str, str]) -> dict[str, str]:
    subject = f"{role} — {fields['subject_hook']}"
    touch1 = (
        f"Assunto: {subject}\n\nOi [Nome], tudo bem?\n\n"
        f"Acabei de me candidatar para {role} na {company}. {fields['intro']}\n\n"
        f"Se fizer sentido trocarmos 15 minutos sobre os desafios da squad, fico a disposicao.\n\n"
        f"Abs,\n{fields['name']}"
    )
    touch2 = (
        f"Assunto: Re: {subject}\n\nOi [Nome], reenviando com um exemplo pratico de arquitetura: "
        f"meu repositorio {fields['repo_name']} ({fields['repo_url']}).\n\nAbs,\n{fields['name']}"
    )
    touch3 = (
        f"Assunto: Re: {subject}\n\nOi [Nome], se outra pessoa estiver conduzindo a vaga de {role} "
        f"na {company}, pode me indicar com quem falar? Obrigado desde ja!\n\nAbs,\n{fields['name']}"
    )
    linkedin_dm = (
        f"Oi [Nome], obrigado pela conexao! Apliquei para {role} na {company} — {fields['dm_hook']}. "
        f"Se voce estiver conduzindo essa frente, adoraria conversar."
    )
    referral = (
        f"Candidato: {fields['name']} | LinkedIn: {fields['linkedin']} | GitHub: {fields['github']}\n"
        f"Resumo: {fields['referral_summary']}"
    )
    return {"touch1": touch1, "touch2": touch2, "touch3": touch3, "linkedin_dm": linkedin_dm, "referral": referral}


def build_outreach_sequence(job: dict[str, Any], profile: dict[str, Any]) -> dict[str, str]:
    """Generate 3-touch email cadence, LinkedIn DM, and forwardable referral blurb."""
    lang, _ = detect_language_and_angle(job["title"], job.get("jd_raw") or "", job.get("geo_bucket", "INTL_ELIGIBLE"))
    role = _clean_role(job["title"])
    fields = _profile_outreach_fields(profile, lang)
    if lang == "pt":
        return _pt_sequence(job["company"], role, fields)
    return _en_sequence(job["company"], role, fields)


def _format_outreach_markdown(job: dict[str, Any], urls: dict[str, str], seq: dict[str, str]) -> str:
    safe_url = sanitize_http_url(job.get("apply_url")) or "—"
    return "\n".join(
        [
            f"# Outbound Playbook — {job['company']} · {_clean_role(job['title'])}",
            "",
            f"- **Job ID:** `{job['id']}` · **Geo:** `{job['geo_bucket']}` · **Score:** `{job['fit_score']}`",
            f"- **Direct ATS:** {safe_url}",
            "",
            "## 1. LinkedIn Search Targets (1 click, human-reviewed)",
            f"- **Hiring Manager / EM:** [Search LinkedIn]({urls['hiring_manager']})",
            f"- **Tech Recruiter / TA:** [Search LinkedIn]({urls['tech_recruiter']})",
            f"- **Peer Referral:** [Search LinkedIn]({urls['peer_referral']})",
            "",
            "## 2. Email Cadence (3 touches, manual send)",
            "### Touch 1 — Day 0 (no links, <90 words)",
            "```text",
            seq["touch1"],
            "```",
            "",
            "### Touch 2 — Day +4 (thread reply + code sample)",
            "```text",
            seq["touch2"],
            "```",
            "",
            "### Touch 3 — Day +9 (polite close)",
            "```text",
            seq["touch3"],
            "```",
            "",
            "## 3. LinkedIn Post-Accept DM",
            "```text",
            seq["linkedin_dm"],
            "```",
            "",
            "## 4. Forwardable Referral Blurb (send only after reply)",
            "```text",
            seq["referral"],
            "```",
            "",
        ]
    )


def generate_outreach_pack(
    conn: Any,
    job_id: int,
    output_root: Path,
    profile_path: Path | None = None,
) -> Path:
    """Write a complete outreach markdown playbook for job_id."""
    job = get_job_by_id(conn, job_id)
    if not job:
        raise ValueError(f"Job ID {job_id} not found")
    profile = load_profile(profile_path)
    urls = build_linkedin_search_urls(job["company"])
    seq = build_outreach_sequence(job, profile)

    slug = slugify(f"{job['company']}_{job['id']}")
    out_dir = output_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"outreach_{slug}.md"
    out_path.write_text(_format_outreach_markdown(job, urls, seq), encoding="utf-8")
    return out_path
