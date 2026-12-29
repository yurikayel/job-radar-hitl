"""Rigorous anti-hallucination grounding auditor for numbers, scope, attribution, entities, and skills."""

from __future__ import annotations

import html
import re
from typing import Any

from .grounding_rules import (
    ARCHITECT_SCOPE_RE,
    AT_COMPANY_RE,
    COMPANY_STOPWORDS,
    CONTEXT_INT_RE,
    DECADE_EXPERIENCE_RE,
    DEFAULT_ALLOWED_SMALL,
    ELEVATED_ROLE_RE,
    FOUNDER_SCOPE_RE,
    HTML_ENTRY_RE,
    KNOWN_TECH_SKILLS,
    LOW_SCOPE_SOURCE_RE,
    METRIC_TOKEN_RE,
    PT_SPELLED_METRIC_RE,
    SENIOR_ROLE_RE,
    SPELLED_METRIC_RE,
    YEARS_COUNT_RE,
    has_bidi_controls,
    is_metrics_todo_id,
    normalize_for_audit,
    normalize_phrase,
    strip_accents,
)

__all__ = [
    "ARCHITECT_SCOPE_RE",
    "AT_COMPANY_RE",
    "COMPANY_STOPWORDS",
    "CONTEXT_INT_RE",
    "DECADE_EXPERIENCE_RE",
    "DEFAULT_ALLOWED_SMALL",
    "ELEVATED_ROLE_RE",
    "FOUNDER_SCOPE_RE",
    "HTML_ENTRY_RE",
    "KNOWN_TECH_SKILLS",
    "LOW_SCOPE_SOURCE_RE",
    "METRIC_TOKEN_RE",
    "PT_SPELLED_METRIC_RE",
    "SENIOR_ROLE_RE",
    "SPELLED_METRIC_RE",
    "YEARS_COUNT_RE",
    "audit_cited_claim",
    "audit_company_attribution",
    "audit_resume_facts",
    "detect_role_drift",
    "detect_scope_inflation",
    "extract_allowed_numbers",
]


def _collect_strings(obj: Any, out: list[str]) -> None:
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings(item, out)
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect_strings(value, out)


def _strip_html(raw: str) -> str:
    no_blocks = re.sub(r"<(style|script)\b[^>]*>.*?</\1>", " ", raw, flags=re.I | re.S)
    return normalize_for_audit(re.sub(r"<[^>]+>", " ", html.unescape(no_blocks)))


def _norm_num(token: str) -> str:
    return token.replace(" ", "").replace(",", "").lower()


def _verified_sections(profile: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in profile.items() if k != "metrics_todo"}


def extract_allowed_numbers(profile: dict[str, Any]) -> set[str]:
    """Extract every factual numeric/metric token present in verified profile sections."""
    texts: list[str] = []
    _collect_strings(_verified_sections(profile), texts)
    return _numbers_from_texts(texts)


def _numbers_from_texts(texts: list[str]) -> set[str]:
    allowed = set(DEFAULT_ALLOWED_SMALL)
    for text in texts:
        for tok in METRIC_TOKEN_RE.findall(text):
            allowed.add(_norm_num(tok))
        for num in CONTEXT_INT_RE.findall(text):
            allowed.add(_norm_num(num))
    return allowed


def _spelled_from_texts(texts: list[str]) -> set[str]:
    phrases: set[str] = set()
    for text in texts:
        for match in SPELLED_METRIC_RE.findall(text):
            phrases.add(normalize_phrase(match))
        for match in PT_SPELLED_METRIC_RE.findall(strip_accents(text)):
            phrases.add(normalize_phrase(match))
    return phrases


def _is_scale_metric(norm: str) -> bool:
    return any(ch in norm for ch in ("%", "k", "m", "b", "+", "x")) or "." in norm


def _find_unauthorized_metrics(plain: str, allowed_nums: set[str], allowed_spelled: set[str]) -> list[str]:
    findings: list[str] = []
    for tok in METRIC_TOKEN_RE.findall(plain):
        norm = _norm_num(tok)
        has_comma = "," in tok
        if (_is_scale_metric(norm) or has_comma) and norm not in allowed_nums and tok not in findings:
            findings.append(tok)
    for match in CONTEXT_INT_RE.finditer(plain):
        raw_num = match.group(1)
        if _norm_num(raw_num) not in allowed_nums and raw_num not in findings:
            findings.append(raw_num)
    for match in SPELLED_METRIC_RE.findall(plain):
        if normalize_phrase(match) not in allowed_spelled and match not in findings:
            findings.append(match)
    for match in PT_SPELLED_METRIC_RE.findall(strip_accents(plain)):
        if normalize_phrase(match) not in allowed_spelled and match not in findings:
            findings.append(match)
    return findings


def detect_scope_inflation(claim_text: str, source_texts: list[str]) -> list[str]:
    """Flag inflated ownership/leadership verbs absent from cited or company source text."""
    claim_norm = strip_accents(normalize_for_audit(claim_text)).lower()
    src_norm = " ".join(strip_accents(normalize_for_audit(t)).lower() for t in source_texts)
    has_founder_src = FOUNDER_SCOPE_RE.search(src_norm) is not None
    has_arch_src = has_founder_src or (ARCHITECT_SCOPE_RE.search(src_norm) is not None)
    findings: list[str] = []
    for match in FOUNDER_SCOPE_RE.findall(claim_norm):
        phrase = normalize_phrase(match)
        if not has_founder_src:
            tag = f"scope_inflation:{phrase}"
            if tag not in findings:
                findings.append(tag)
    for match in ARCHITECT_SCOPE_RE.findall(claim_norm):
        phrase = normalize_phrase(match)
        if not has_arch_src:
            tag = f"scope_inflation:{phrase}"
            if tag not in findings:
                findings.append(tag)
    return findings


def _max_source_years(src_norm: str) -> int:
    return max((int(num) for num in YEARS_COUNT_RE.findall(src_norm)), default=0)


def _append_unique(findings: list[str], tag: str) -> None:
    if tag not in findings:
        findings.append(tag)


def detect_role_drift(claim_text: str, source_texts: list[str]) -> list[str]:
    """Flag inflated role/seniority titles or decade-level experience absent from source text."""
    claim_norm = strip_accents(normalize_for_audit(claim_text)).lower()
    src_norm = " ".join(strip_accents(normalize_for_audit(t)).lower() for t in source_texts)
    findings: list[str] = []
    for match in ELEVATED_ROLE_RE.findall(claim_norm):
        phrase = normalize_phrase(match)
        if not re.search(rf"\b{re.escape(phrase)}\b", src_norm):
            _append_unique(findings, f"role_drift:{phrase}")
    has_senior_src = re.search(r"\b(?:senior|sr)\b", src_norm) is not None
    if SENIOR_ROLE_RE.search(claim_norm) and not has_senior_src:
        _append_unique(findings, "role_drift:senior")
    max_years = _max_source_years(src_norm)
    for match in DECADE_EXPERIENCE_RE.findall(claim_norm):
        phrase = normalize_phrase(match)
        required = 20 if phrase.startswith(("decades", "decadas")) else 10
        if phrase.startswith(("over ", "more than ", "mais de ")):
            required = 11
        if phrase not in src_norm and max_years < required:
            _append_unique(findings, f"years_drift:{phrase}")
    return findings


def _verified_entities(profile: dict[str, Any]) -> tuple[set[str], str]:
    texts: list[str] = []
    _collect_strings(_verified_sections(profile), texts)
    corpus_low = " ".join(texts).lower()
    companies: set[str] = set()
    for exp in profile.get("experiences", []):
        if exp.get("company"):
            companies.add(str(exp["company"]).lower())
    for app in profile.get("projects", {}).get("production_apps", []):
        if app.get("name"):
            companies.add(str(app["name"]).lower())
    for edu in profile.get("education", []):
        if edu.get("institution"):
            companies.add(str(edu["institution"]).lower())
    return companies, corpus_low


def _find_undeclared_skills(plain: str, corpus_low: str) -> list[str]:
    findings: list[str] = []
    for skill in KNOWN_TECH_SKILLS:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(skill)}(?![A-Za-z0-9])", re.IGNORECASE)
        if pattern.search(plain) and not pattern.search(corpus_low):
            findings.append(f"undeclared_skill:{skill}")
    return findings


def _is_known_company(candidate: str, verified_companies: set[str], corpus_low: str) -> bool:
    cand_low = candidate.lower().strip()
    if candidate in COMPANY_STOPWORDS or cand_low in verified_companies:
        return True
    first_word = candidate.split()[0]
    if first_word in COMPANY_STOPWORDS:
        return True
    return any(cand_low in known or known in cand_low for known in verified_companies) or (
        re.search(rf"\b{re.escape(cand_low)}\b", corpus_low) is not None
    )


def _find_invented_companies(plain: str, verified_companies: set[str], corpus_low: str) -> list[str]:
    findings: list[str] = []
    for match in AT_COMPANY_RE.finditer(plain):
        cand = match.group(1).rstrip(".,;:")
        if len(cand) < 2 or _is_known_company(cand, verified_companies, corpus_low):
            continue
        tag = f"unverified_entity:{cand}"
        if tag not in findings:
            findings.append(tag)
    return findings


def _company_corpus(profile: dict[str, Any], company: str) -> list[str]:
    target = company.strip().lower()
    texts: list[str] = []
    for exp in profile.get("experiences", []):
        if str(exp.get("company", "")).strip().lower() == target:
            _collect_strings(exp, texts)
    first_tok = target.split()[0] if target else ""
    for app in profile.get("projects", {}).get("production_apps", []):
        name = str(app.get("name", "")).strip().lower()
        if name == target or (first_tok and first_tok in name):
            _collect_strings(app, texts)
    return texts


def _audit_block(company: str, text: str, profile: dict[str, Any]) -> list[str]:
    plain = _strip_html(text)
    texts = _company_corpus(profile, company)
    if not texts:
        return [f"unknown_company_block:{company}"]
    allowed_nums = _numbers_from_texts(texts)
    allowed_spelled = _spelled_from_texts(texts)
    bad = _find_unauthorized_metrics(plain, allowed_nums, allowed_spelled)
    findings = [f"cross_company_metric:{company}:{tok}" for tok in bad]
    findings.extend(detect_scope_inflation(plain, texts))
    findings.extend(detect_role_drift(plain, texts))
    return findings


def audit_company_attribution(claims: list[dict[str, str]], profile: dict[str, Any]) -> list[str]:
    """Verify each claim's metrics and scope belong strictly to the attributed company block."""
    findings: list[str] = []
    for claim in claims:
        company = claim.get("company", "").strip()
        text = claim.get("text", "")
        if company and text:
            findings.extend(_audit_block(company, text, profile))
    return findings


def _audit_html_blocks(raw_html: str, profile: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    for company, block_html in HTML_ENTRY_RE.findall(raw_html):
        findings.extend(_audit_block(html.unescape(company), block_html, profile))
    return findings


def audit_resume_facts(rendered_text: str, profile: dict[str, Any]) -> list[str]:
    """Return unbacked metrics, PT/EN spelled numbers, scope inflation, cross-company leaks, entities, or skills."""
    plain = _strip_html(rendered_text)
    texts: list[str] = []
    _collect_strings(_verified_sections(profile), texts)
    allowed_nums = _numbers_from_texts(texts)
    allowed_spelled = _spelled_from_texts(texts)
    companies, corpus_low = _verified_entities(profile)

    findings = ["bidi_control_chars"] if has_bidi_controls(html.unescape(rendered_text)) else []
    findings.extend(_find_unauthorized_metrics(plain, allowed_nums, allowed_spelled))
    findings.extend(detect_scope_inflation(plain, texts))
    findings.extend(detect_role_drift(plain, texts))
    findings.extend(_find_undeclared_skills(plain, corpus_low))
    findings.extend(_find_invented_companies(plain, companies, corpus_low))
    if "data-company=" in rendered_text:
        findings.extend(_audit_html_blocks(rendered_text, profile))
    return list(dict.fromkeys(findings))


def audit_cited_claim(
    text: str, citations: list[str], chunk_texts: dict[str, str], profile: dict[str, Any]
) -> list[str]:
    """Audit a single bullet strictly against the literal text of its cited source_ids."""
    if not citations:
        return ["missing_citations"]
    missing = [cid for cid in citations if cid not in chunk_texts or is_metrics_todo_id(cid)]
    if missing:
        return [f"unknown_citation:{cid}" for cid in missing]
    plain = normalize_for_audit(text)
    cited_blobs = [chunk_texts[cid] for cid in citations]
    allowed_nums = _numbers_from_texts(cited_blobs)
    allowed_spelled = _spelled_from_texts(cited_blobs)
    findings = ["bidi_control_chars"] if has_bidi_controls(text) else []
    findings.extend(_find_unauthorized_metrics(plain, allowed_nums, allowed_spelled))
    findings.extend(detect_scope_inflation(plain, cited_blobs))
    findings.extend(detect_role_drift(plain, cited_blobs))
    _, corpus_low = _verified_entities(profile)
    findings.extend(_find_undeclared_skills(plain, corpus_low))
    return list(dict.fromkeys(findings))
