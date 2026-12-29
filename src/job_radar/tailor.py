"""Factual RAG resume compiler, anti-hallucination auditor, and 1-page PDF builder."""

from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .db import get_job_by_id, record_resume_version
from .grounding import audit_resume_facts, extract_allowed_numbers
from .grounding_rules import strip_invisible_controls
from .llm import StructuredOutputError, validate_selected_source_ids
from .retrieval import EvidenceItem, HybridRetriever, chunk_profile
from .telemetry import Tracer, write_spans_jsonl

__all__ = [
    "audit_resume_facts",
    "build_tailored_html",
    "detect_language_and_angle",
    "extract_allowed_numbers",
    "load_profile",
    "render_pdf_one_page",
    "resolve_profile_path",
    "select_grounded_bullets",
    "slugify",
    "tailor_for_job",
    "tailor_for_job_traced",
    "validate_pack_source_ids",
]

PT_SIGNAL_RE = re.compile(
    r"\b(vaga|desenvolvedor|engenheiro|experi[êe]ncia|requisitos|responsabilidades|remoto|sênior|atua[çc][ãa]o|aplicativos)\b",
    re.I,
)
INLINE_CSS = (
    "@page { size: A4; margin: 10mm 13mm; } "
    "body { font-family: Arial, sans-serif; font-size: 9.2pt; line-height: 1.28; color: #1a1a1a; margin: 0; } "
    "h1 { font-size: 18pt; margin: 0 0 2px; } "
    "h2 { font-size: 10pt; text-transform: uppercase; border-bottom: 1px solid #ccc; margin: 8px 0 4px; } "
    "p, ul { margin: 2px 0; } ul { padding-left: 16px; } "
    ".entry-head { display: flex; justify-content: space-between; font-weight: bold; } "
    ".contact, .role { font-size: 8.6pt; color: #444; }"
)


def slugify(text: str) -> str:
    """Convert text into a safe lowercase filesystem slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return cleaned[:48] or "role"


def resolve_profile_path(explicit_path: Path | None = None) -> Path:
    """Resolve user profile path via arg, env var, or fictional example fallback."""
    if explicit_path is not None:
        return explicit_path
    env_path = os.environ.get("JOB_RADAR_PROFILE")
    if env_path:
        return Path(env_path)
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "examples" / "profile.example.yaml"


def load_profile(profile_path: Path | None = None) -> dict[str, Any]:
    """Load the factual YAML career database."""
    target = resolve_profile_path(profile_path)
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Profile YAML must be a mapping: {target}")
    return dict(loaded)


def detect_language_and_angle(title: str, jd: str, geo_bucket: str) -> tuple[str, str]:
    """Choose CV language ('en' or 'pt') and summary angle from job context."""
    blob = f"{title} {jd}"
    lang = "pt" if (geo_bucket == "BR_ELIGIBLE" and PT_SIGNAL_RE.search(blob)) else "en"
    if re.search(r"\b(payment|payments|pos|fintech|banking|pagamentos|wallet|card)\b", blob, re.I):
        return lang, "fintech_payments"
    if re.search(r"\b(sdk|kmp|kotlin\s+multiplatform|swift|ios|ai[- ]driven|agentic)\b", blob, re.I):
        return lang, "platform_sdk_kmp"
    return lang, "senior_android_general"


def select_grounded_bullets(
    profile: dict[str, Any],
    jd: str,
    lang: str = "en",
    retriever: HybridRetriever | None = None,
) -> dict[str, EvidenceItem]:
    """Score experience bullets with hybrid BM25 + embedding retrieval and return source_id map."""
    active = retriever or HybridRetriever.from_profile(profile, lang=lang)
    evidence = active.retrieve(
        jd or "Android Kotlin", top_k=max(1, len(active.chunks)), kind_filter="experience_bullet"
    )
    return {item.source_id: item for item in evidence}


def _rank_skills(skills_dict: dict[str, list[str]], jd: str) -> str:
    jd_low = jd.lower()
    labels = {
        "android_core": "Android",
        "architecture": "Architecture",
        "quality_delivery": "Quality & Delivery",
        "security": "Security",
        "additional": "Additional",
    }
    lines: list[str] = []
    for key, items in skills_dict.items():
        ordered = sorted(items, key=lambda s: 0 if s.lower() in jd_low else 1)
        label = labels.get(key, key.replace("_", " ").title())
        lines.append(f"<p><b>{html.escape(label)}:</b> {', '.join(html.escape(i) for i in ordered)}</p>")
    return "\n  ".join(lines)


def _render_entry(title: str, org: str, date_str: str, items: list[dict[str, Any]]) -> str:
    lis = "\n      ".join(
        f'<li data-source-id="{html.escape(item["source_id"])}">{html.escape(item["text"])}</li>' for item in items
    )
    return (
        f'  <div class="entry" data-company="{html.escape(org)}">\n'
        f'    <div class="entry-head"><span>{html.escape(title)} · {html.escape(org)}</span>'
        f"<span>{html.escape(date_str)}</span></div>\n"
        f"    <ul>\n      {lis}\n    </ul>\n  </div>"
    )


def _rank_company_bullets(
    exp: dict[str, Any],
    lang: str,
    evidence_map: dict[str, EvidenceItem],
) -> list[dict[str, Any]]:
    text_key = "text_pt" if lang == "pt" else "text_en"
    exp_id = slugify(exp.get("id") or exp.get("company") or "exp")
    entries: list[dict[str, Any]] = []
    for bullet in exp.get("bullets", []):
        source_id = f"exp:{exp_id}:{slugify(bullet.get('id') or 'bullet')}"
        ev = evidence_map.get(source_id)
        entries.append(
            {
                "id": bullet["id"],
                "company": exp.get("company", ""),
                "text": bullet.get(text_key) or bullet.get("text_en", ""),
                "citations": [source_id],
                "source_id": source_id,
                "hybrid_score": ev.hybrid_score if ev else 0.0,
            }
        )
    return sorted(entries, key=lambda item: (-item["hybrid_score"], item["id"]))


def _build_experiences(
    profile: dict[str, Any],
    lang: str,
    jd: str,
    retriever: HybridRetriever | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    evidence_map = select_grounded_bullets(profile, jd, lang=lang, retriever=retriever)
    role_key = "role_pt" if lang == "pt" else "role_en"
    selected: list[dict[str, Any]] = []
    blocks: list[str] = []
    for exp in profile.get("experiences", []):
        ranked = _rank_company_bullets(exp, lang, evidence_map)
        selected.extend(ranked)
        role = exp.get(role_key) or exp.get("role_en", "")
        blocks.append(_render_entry(role, exp.get("company", ""), exp.get("period", ""), ranked))
    validate_selected_source_ids([cid for item in selected for cid in item["citations"]], set(evidence_map))
    return "\n\n".join(blocks), selected


def _format_contact_links(links: dict[str, str]) -> str:
    parts: list[str] = []
    for url in links.values():
        display = re.sub(r"^https?://", "", url).rstrip("/")
        parts.append(f'<a href="{html.escape(url)}">{html.escape(display)}</a>')
    return " · ".join(parts)


def _build_projects_html(profile: dict[str, Any], lang: str) -> str:
    projects = profile.get("projects", {})
    apps = " · ".join(f"{a['name']} ({a['verified_downloads']})" for a in projects.get("production_apps", []))
    lines: list[str] = []
    if apps:
        lines.append(f'<p class="plain"><b>Production apps:</b> {html.escape(apps)}</p>')
    featured = projects.get("featured_repo")
    if featured:
        summary = featured.get("summary_pt" if lang == "pt" else "summary_en", "")
        label = featured.get("label") or re.sub(r"^https?://", "", featured.get("repo", ""))
        repo_url = html.escape(featured.get("repo", ""))
        lines.append(
            f'<p class="plain"><b>{html.escape(featured.get("name", "Project"))}</b> '
            f'(<a href="{repo_url}">{html.escape(label)}</a>): {html.escape(summary)}</p>'
        )
    return "\n  ".join(lines)


def _build_education_html(profile: dict[str, Any]) -> str:
    lines = [
        f'<p class="plain"><b>{html.escape(item["institution"])}</b> · {html.escape(item["details"])}</p>'
        for item in profile.get("education", [])
    ]
    langs = " · ".join(profile.get("identity", {}).get("languages", []))
    if langs:
        lines.append(f'<p class="plain"><b>Languages:</b> {html.escape(langs)}</p>')
    return "\n  ".join(lines)


def _build_summary(profile: dict[str, Any], lang: str, angle: str, jd: str) -> str:
    summaries = profile.get("summary_angles_pt" if lang == "pt" else "summary_angles", {})
    summary = str(summaries.get(angle) or summaries.get("senior_android_general", ""))
    if "ai" in jd.lower():
        summary += str(profile.get("summary_ai_addon", {}).get(lang, ""))
    return summary


def build_tailored_html_with_citations(
    job: dict[str, Any],
    profile: dict[str, Any],
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    """Build single-column ATS-safe HTML with source_id citations for every experience bullet."""
    jd = job.get("jd_raw") or ""
    lang, angle = detect_language_and_angle(job["title"], jd, job.get("geo_bucket", "INTL_ELIGIBLE"))
    ident = profile["identity"]
    mode = profile.get("work_modes", {}).get("brazil" if lang == "pt" else "international", "")
    summary = _build_summary(profile, lang, angle, jd)
    exp_html, selected = _build_experiences(profile, lang, jd, retriever=retriever)
    skills_html = _rank_skills(profile.get("skills", {}), jd)
    role_hdr = strip_invisible_controls(re.sub(r"\[[^\]]+\]\s*", "", job["title"]).split(",")[0]).strip()
    links_html = _format_contact_links(ident.get("links", {}))
    email = html.escape(ident.get("email", ""))
    tags = html.escape(ident.get("role_tags", ""))
    doc = (
        f'<!DOCTYPE html>\n<html lang="{"pt-BR" if lang == "pt" else "en"}">\n<head>\n'
        f'<meta charset="UTF-8">\n<title>{html.escape(ident["name"])} - {html.escape(role_hdr)}</title>\n'
        f'<style>{INLINE_CSS}</style>\n</head>\n<body><div class="page">\n<header>\n'
        f"  <h1>{html.escape(ident['name'])}</h1>\n"
        f'  <div class="role">{html.escape(role_hdr)}{f" · {tags}" if tags else ""}</div>\n'
        f'  <div class="contact">{html.escape(ident.get("location", ""))} · {html.escape(ident.get("phone", ""))} · '
        f'<a href="mailto:{email}">{email}</a> · {links_html}<br>{html.escape(mode)}</div>\n</header>\n'
        f"<section><h2>{'Resumo profissional' if lang == 'pt' else 'Summary'}</h2><p>{html.escape(summary)}</p></section>\n"
        f"<section><h2>{'Competências' if lang == 'pt' else 'Skills'}</h2>{skills_html}</section>\n"
        f"<section><h2>{'Experiência profissional' if lang == 'pt' else 'Experience'}</h2>{exp_html}</section>\n"
        f"<section><h2>{'Apps e projetos' if lang == 'pt' else 'Selected Work'}</h2>{_build_projects_html(profile, lang)}</section>\n"
        f"<section><h2>{'Formação e idiomas' if lang == 'pt' else 'Education & Languages'}</h2>{_build_education_html(profile)}</section>\n"
        f"</div></body></html>"
    )
    return {
        "html": doc,
        "lang": lang,
        "angle": angle,
        "bullet_ids": [item["id"] for item in selected],
        "selected_bullets": selected,
        "citations": [cid for item in selected for cid in item["citations"]],
    }


def build_tailored_html(job: dict[str, Any], profile: dict[str, Any]) -> tuple[str, str, str, list[str]]:
    """Build single-column ATS-safe HTML tailored to a job without inventing facts."""
    pack = build_tailored_html_with_citations(job, profile)
    return pack["html"], pack["lang"], pack["angle"], pack["bullet_ids"]


def _find_chrome_executable() -> str | None:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    for candidate in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(candidate)
        if found:
            return found
    win_chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    return str(win_chrome) if win_chrome.exists() else None


def render_pdf_one_page(html_path: Path, pdf_path: Path) -> int:
    """Render an HTML resume to PDF via headless Chrome and return page count."""
    chrome_exe = _find_chrome_executable()
    if not chrome_exe:
        raise FileNotFoundError("Headless Chrome/Chromium executable not found. Set CHROME_BIN to render PDFs.")
    file_url = html_path.resolve().as_uri()
    cmd = [
        chrome_exe,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        file_url,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raw = pdf_path.read_bytes()
    return raw.count(b"/Type /Page") - raw.count(b"/Type /Pages")


def _render_and_record(
    conn: Any,
    job: dict[str, Any],
    profile: dict[str, Any],
    pack: dict[str, Any],
    output_root: Path,
) -> tuple[Path, Path, int]:
    slug = slugify(f"{job['company']}_{job['id']}")
    candidate_slug = slugify(profile["identity"]["name"])
    out_dir = output_root / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / f"cv_{slug}.html"
    pdf_path = out_dir / f"{candidate_slug}_{slug}.pdf"
    html_path.write_text(pack["html"], encoding="utf-8")
    pages = render_pdf_one_page(html_path, pdf_path)
    meta = {
        "angle": f"{pack['angle']}_{pack['lang']}",
        "bullets": pack["bullet_ids"],
        "overlap": job.get("keyword_overlap_pct") or 0.0,
        "passed": True,
        "pdf": str(pdf_path),
    }
    record_resume_version(conn, job["id"], meta)
    return html_path, pdf_path, pages


def _build_tailor_result(
    job: dict[str, Any],
    pack: dict[str, Any],
    html_path: Path,
    pdf_path: Path,
    pages: int,
) -> dict[str, Any]:
    return {
        "job_id": job["id"],
        "company": job["company"],
        "title": job["title"],
        "html": str(html_path),
        "pdf": str(pdf_path),
        "pages": pages,
        "audit_passed": True,
        "citations": pack["citations"],
        "selected_bullets": pack["selected_bullets"],
    }


def validate_pack_source_ids(pack: dict[str, Any], profile: dict[str, Any]) -> None:
    """Reject metrics_todo:* or unknown source_ids in a tailoring pack before audit or PDF render."""
    lang = str(pack.get("lang") or "en")
    allowed = {chunk.source_id for chunk in chunk_profile(profile, lang=lang)}
    selected_ids = list(pack.get("citations") or [])
    for bullet in pack.get("selected_bullets") or []:
        if isinstance(bullet, dict):
            selected_ids.extend(bullet.get("citations") or [])
            sid = bullet.get("source_id")
            if isinstance(sid, str):
                selected_ids.append(sid)
    try:
        validate_selected_source_ids(selected_ids, allowed)
    except StructuredOutputError as exc:
        raise ValueError(f"Source ID gate failed! {exc}") from exc


def tailor_for_job_traced(
    conn: Any,
    job_id: int,
    output_root: Path,
    profile_path: Path | None = None,
    trace_out: Path | None = None,
) -> dict[str, Any]:
    """Generate audited 1-page resume while recording retrieve, grounding, and pdf spans."""
    tracer = Tracer()
    try:
        job = get_job_by_id(conn, job_id)
        if not job:
            raise ValueError(f"Job ID {job_id} not found")
        profile = load_profile(profile_path)
        with tracer.span("retrieve", {"job_id": job_id}) as attrs:
            pack = build_tailored_html_with_citations(job, profile)
            validate_pack_source_ids(pack, profile)
            attrs["citations"] = len(pack["citations"])
        with tracer.span("grounding_audit", {"job_id": job_id}) as attrs:
            unauthorized = audit_resume_facts(pack["html"], profile)
            attrs["violations"] = len(unauthorized)
            if unauthorized:
                raise ValueError(f"Fact audit failed! Unauthorized facts: {unauthorized}")
        with tracer.span("pdf_render", {"job_id": job_id}) as attrs:
            html_path, pdf_path, pages = _render_and_record(conn, job, profile, pack, output_root)
            attrs["pages"] = pages
            if pages != 1:
                raise ValueError(f"Resume page limit violated: expected 1 page, got {pages}.")
        return _build_tailor_result(job, pack, html_path, pdf_path, pages)
    finally:
        if trace_out is not None:
            write_spans_jsonl(tracer.spans, trace_out)


def tailor_for_job(
    conn: Any,
    job_id: int,
    output_root: Path,
    profile_path: Path | None = None,
    allow_multipage: bool = False,
) -> dict[str, Any]:
    """Generate audited 1-page HTML+PDF tailored for job_id and log to SQLite."""
    job = get_job_by_id(conn, job_id)
    if not job:
        raise ValueError(f"Job ID {job_id} not found")
    profile = load_profile(profile_path)
    pack = build_tailored_html_with_citations(job, profile)
    validate_pack_source_ids(pack, profile)
    unauthorized = audit_resume_facts(pack["html"], profile)
    if unauthorized:
        raise ValueError(f"Fact audit failed! Unauthorized facts: {unauthorized}")
    html_path, pdf_path, pages = _render_and_record(conn, job, profile, pack, output_root)
    if pages != 1 and not allow_multipage:
        raise ValueError(f"Resume page limit violated: expected 1 page, got {pages}.")
    return _build_tailor_result(job, pack, html_path, pdf_path, pages)
