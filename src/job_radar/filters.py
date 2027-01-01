"""Deterministic job filtering, geo-eligibility, blocker detection, and scoring."""

from __future__ import annotations

import hashlib
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass
from typing import Any

_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
_UNSAFE_URL_CHARS_RE = re.compile(r"[\s\x00-\x1f\x7f()\[\]<>`\\]")

KEYWORD_OVERLAP_MIN_PCT = 40.0
KEYWORD_OVERLAP_MAX_PCT = 59.0

US_EU_ONLY_RE = re.compile(
    r"\b(us[- ]only|united states only|must reside in the us|work authorization in the us|"
    r"w-?2 only|no visa sponsorship|citizenship required|green card|us citizens only|"
    r"authorized to work in the united states|uk only|eu residents only|right to work in the uk|"
    r"must be located in (the )?(us|usa|uk|canada|eu|europe)|remote\s*-\s*(us|usa|uk|canada|emea)\b)\b",
    re.IGNORECASE,
)

US_EU_LOC_RE = re.compile(
    r"\b(united\s+states|usa|us\b|canada|uk|united\s+kingdom|poland|germany|austria|"
    r"europe|emea|san\s+francisco|new\s+york|seattle|london|berlin|amsterdam)\b",
    re.IGNORECASE,
)

LATAM_GLOBAL_RE = re.compile(
    r"\b(latam|latin america|brazil|brasil|south america|americas|worldwide|anywhere|"
    r"global remote|contractor|b2b|eor|deel|utc-?3|est overlap|us time ?zones)\b",
    re.IGNORECASE,
)

BR_RE = re.compile(r"\b(brazil|brasil|s[aã]o paulo|clt|pj)\b", re.IGNORECASE)
REMOTE_RE = re.compile(r"\b(remote|remoto|anywhere|worldwide|home office)\b", re.IGNORECASE)

ANDROID_TITLE_RE = re.compile(r"\b(android|kotlin|mobile)\b", re.IGNORECASE)
NON_ANDROID_TITLE_RE = re.compile(
    r"\b(machine\s+learning|ml\s+engineer|data\s+scientist|web\s+sdk|maui|\.net|"
    r"frontend|front-?end|devops|sre|sales|recruiter|accountant|banco\s+de\s+talentos)\b",
    re.IGNORECASE,
)

BLOCKER_PATTERNS: list[tuple[str, re.Pattern[str], bool]] = [
    ("US_EU_ONLY", US_EU_ONLY_RE, False),
    (
        "DEGREE_REQUIRED",
        re.compile(
            r"\b(bachelor'?s degree required|bs,? ms or ph\.?d|gradua[çc][ãa]o completa|"
            r"ensino superior completo|cs degree required)\b",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "IOS_PRIMARY",
        re.compile(r"\b(deep ios/swift|ios engineer|swiftui|staff ios|lead ios)\b", re.IGNORECASE),
        False,
    ),
    ("REACT_NATIVE_PRIMARY", re.compile(r"\b(react native|typescript mobile)\b", re.I), True),
    (
        "JUNIOR_OR_INTERN",
        re.compile(r"\b(intern|est[áa]gio|j[úu]nior|junior|jr\.?|trainee|entry[- ]level)\b", re.I),
        True,
    ),
    ("BACKEND_ONLY", re.compile(r"\b(back-?end|backend)\b", re.I), True),
]

CORE_WEIGHTS: list[tuple[str, re.Pattern[str], int]] = [
    ("kotlin", re.compile(r"\bkotlin\b", re.I), 12),
    ("android", re.compile(r"\bandroid\b", re.I), 12),
    ("compose", re.compile(r"\bjetpack\s+compose\b|\bcompose\b", re.I), 9),
    ("coroutines_flow", re.compile(r"\b(coroutines|kotlin\s+flow|stateflow)\b", re.I), 7),
    ("arch", re.compile(r"\b(clean\s+architecture|mvvm|mvi|modularization|modular)\b", re.I), 8),
    ("sdk", re.compile(r"\bsdk\b", re.I), 8),
    ("payments_pos", re.compile(r"\b(payment|payments|pos|fintech|banking|pagamentos)\b", re.I), 9),
    ("kmp", re.compile(r"\b(kmp|kotlin\s+multiplatform)\b", re.I), 7),
    ("testing", re.compile(r"\b(junit|espresso|tdd|unit\s+test|automated\s+test)\b", re.I), 6),
    ("cicd", re.compile(r"\b(ci/cd|github\s+actions|jenkins|fastlane|bitrise)\b", re.I), 4),
    ("offline", re.compile(r"\b(offline-first|room|sqlite|local\s+persistence)\b", re.I), 5),
    ("swift", re.compile(r"\bswift\b", re.I), 4),
    ("ai", re.compile(r"\b(ai[- ]assisted|ai[- ]driven|claude|cursor|copilot|llm)\b", re.I), 4),
]

BLOCKER_PENALTIES: dict[str, int] = {
    "US_EU_ONLY": 35,
    "BACKEND_ONLY": 35,
    "JUNIOR_OR_INTERN": 30,
    "REACT_NATIVE_PRIMARY": 25,
    "IOS_PRIMARY": 12,
    "DEGREE_REQUIRED": 10,
}

CONTRACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CLT", re.compile(r"\bclt\b", re.I)),
    ("PJ", re.compile(r"\b(?:pj|pessoa\s+jur[ií]dica)\b", re.I)),
    ("B2B", re.compile(r"\b(?:b2b|business[- ]to[- ]business)\b", re.I)),
    ("EOR", re.compile(r"\b(?:eor|employer\s+of\s+record)\b", re.I)),
]

WORK_MODE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "REMOTE",
        re.compile(
            r"\b(?:remote|remoto|remota|100%\s*remoto|trabalho\s+remoto|home\s+office|anywhere|worldwide)\b", re.I
        ),
    ),
    ("HYBRID", re.compile(r"\b(?:h[ií]brido|h[ií]brida|hybrid)\b", re.I)),
    ("ONSITE", re.compile(r"\b(?:presencial|on[- ]?site|in[- ]?office|in[- ]?person)\b", re.I)),
]

OVERLAP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("UTC-3", re.compile(r"\b(?:utc\s*-?\s*3|gmt\s*-?\s*3|brt|hor[áa]rio\s+de\s+bras[íi]lia)\b", re.I)),
    (
        "BRAZIL_OVERLAP",
        re.compile(
            r"\b(?:brazil(?:ian)?\s+(?:overlap|time\s*zones?|hours?)|overlap\s+with\s+brazil|"
            r"br\s+overlap|hor[áa]rio\s+(?:do\s+)?brasil|fuso\s+(?:do\s+)?brasil)\b",
            re.I,
        ),
    ),
    (
        "US_OVERLAP",
        re.compile(r"\b(?:us[- ]?(?:east|time\s*zones?)\s+overlap|est\s+overlap|overlap\s+with\s+us)\b", re.I),
    ),
]


@dataclass(frozen=True)
class ContractProfile:
    """Structured PT<->EN contract model, work modality, and timezone overlap flags."""

    contract_models: tuple[str, ...]
    work_modes: tuple[str, ...]
    overlap_signals: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize contract and modality flags to a plain JSON-compatible dictionary."""
        return {
            "contract_models": list(self.contract_models),
            "work_modes": list(self.work_modes),
            "overlap_signals": list(self.overlap_signals),
            "is_clt": "CLT" in self.contract_models,
            "is_pj": "PJ" in self.contract_models,
            "is_b2b": "B2B" in self.contract_models,
            "is_eor": "EOR" in self.contract_models,
            "is_remote": "REMOTE" in self.work_modes,
            "is_hybrid": "HYBRID" in self.work_modes,
            "is_onsite": "ONSITE" in self.work_modes,
            "has_br_overlap": any(sig in self.overlap_signals for sig in ("UTC-3", "BRAZIL_OVERLAP")),
        }


@dataclass(frozen=True)
class JobScore:
    """Combined deterministic fit score, geo eligibility, blockers, and contract metadata."""

    fit_score: int
    keyword_overlap_pct: float
    geo_bucket: str
    hard_blockers: tuple[str, ...]
    contract_profile: ContractProfile


def _norm_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower().strip())


def sanitize_http_url(raw_url: str | None) -> str:
    """Return raw_url only when it is a clean http/https URL safe for Markdown links."""
    if not isinstance(raw_url, str) or not raw_url or _UNSAFE_URL_CHARS_RE.search(raw_url):
        return ""
    if any(unicodedata.category(ch) == "Cf" for ch in raw_url):
        return ""
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES:
        return ""
    try:
        _ = parsed.port
    except ValueError:
        return ""
    host = parsed.hostname
    if not host or not host.strip(".") or ".." in host:
        return ""
    if parsed.username is not None or parsed.password is not None:
        return ""
    return raw_url


def make_dedup_hash(company: str, title: str) -> str:
    """Create a deterministic short hash stripping bracketed IDs and geo noise."""
    clean_title = re.sub(r"\[[^\]]+\]", " ", title)
    clean_title = re.sub(r"\b(remote|remoto|latam|brazil|brasil|hiring)\b", " ", clean_title, flags=re.I)
    payload = f"{_norm_token(company)}::{_norm_token(clean_title)}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _has_us_eu_restriction(location_str: str, description: str, has_global: bool) -> bool:
    if has_global:
        return False
    if US_EU_ONLY_RE.search(f"{location_str} {description}"):
        return True
    return bool(US_EU_LOC_RE.search(location_str))


def classify_geo_eligibility(
    location_str: str,
    description: str,
    is_remote: bool = False,
    title: str = "",
) -> str:
    """Classify stack relevance and geographic eligibility for Americas remote (UTC-3)."""
    if title and (not ANDROID_TITLE_RE.search(title) or NON_ANDROID_TITLE_RE.search(title)):
        return "IRRELEVANT_STACK"
    blob = f"{title} {location_str} {description}"
    if not ANDROID_TITLE_RE.search(blob):
        return "IRRELEVANT_STACK"
    if BR_RE.search(f"{location_str} {title}") or (BR_RE.search(description) and REMOTE_RE.search(blob)):
        return "BR_ELIGIBLE"
    if not is_remote and not REMOTE_RE.search(f"{location_str} {title}"):
        return "ONSITE_NON_BR"

    has_global = bool(LATAM_GLOBAL_RE.search(blob))
    if _has_us_eu_restriction(location_str, description, has_global):
        return "REJECT_US_EU_ONLY"
    return "INTL_ELIGIBLE" if has_global else "AMBIGUOUS_REMOTE_REVIEW"


def detect_hard_blockers(title: str, description: str, location_str: str = "") -> list[str]:
    """Identify objective disqualifiers or caveats from title, location, and JD."""
    full_blob = f"{title} {location_str} {description}"
    has_global = bool(LATAM_GLOBAL_RE.search(full_blob))
    blockers: list[str] = []
    for label, pattern, title_only in BLOCKER_PATTERNS:
        target = title if title_only else full_blob
        if pattern.search(target) and not (label == "US_EU_ONLY" and has_global):
            blockers.append(label)
    if _has_us_eu_restriction(location_str, description, has_global) and "US_EU_ONLY" not in blockers:
        blockers.append("US_EU_ONLY")
    return blockers


def is_overlap_in_target_window(
    overlap_pct: float,
    low: float = KEYWORD_OVERLAP_MIN_PCT,
    high: float = KEYWORD_OVERLAP_MAX_PCT,
) -> bool:
    """Return True when keyword overlap sits inside the calibrated target window."""
    return low <= overlap_pct <= high


def score_job_deterministic(
    title: str,
    description: str,
    geo_bucket: str,
    blockers: list[str],
) -> tuple[int, float]:
    """Compute a 0-100 fit score and core stack keyword overlap percentage."""
    blob = f"{title} {description}"
    raw_score = 0
    matched_count = 0
    for _, pattern, weight in CORE_WEIGHTS:
        if pattern.search(blob):
            raw_score += weight
            matched_count += 1

    if re.search(r"\b(senior|s[êe]nior|sr\.?|lead|staff|tech\s+lead|principal)\b", title, re.I):
        raw_score += 8
    if geo_bucket in ("BR_ELIGIBLE", "INTL_ELIGIBLE"):
        raw_score += 5
    for blocker in blockers:
        raw_score -= BLOCKER_PENALTIES.get(blocker, 10)

    overlap_pct = round((matched_count / len(CORE_WEIGHTS)) * 100.0, 1)
    return max(0, min(100, raw_score)), overlap_pct


def _match_labels(patterns: list[tuple[str, re.Pattern[str]]], blob: str) -> tuple[str, ...]:
    return tuple(label for label, pattern in patterns if pattern.search(blob))


def detect_contract_and_modality(title: str, description: str, location_str: str = "") -> ContractProfile:
    """Detect PT<->EN contract models, work modality, and timezone overlap signals."""
    blob = f"{title} {location_str} {description}"
    contracts = _match_labels(CONTRACT_PATTERNS, blob)
    modes = _match_labels(WORK_MODE_PATTERNS, blob)
    overlaps = _match_labels(OVERLAP_PATTERNS, blob)
    return ContractProfile(contract_models=contracts, work_modes=modes, overlap_signals=overlaps)


def evaluate_job(
    title: str,
    description: str,
    location_str: str = "",
    is_remote: bool = False,
) -> JobScore:
    """Compute geo bucket, blockers, deterministic fit score, and contract/modality profile."""
    geo = classify_geo_eligibility(location_str, description, is_remote, title=title)
    blockers = detect_hard_blockers(title, description, location_str)
    score, overlap = score_job_deterministic(title, description, geo, blockers)
    contract = detect_contract_and_modality(title, description, location_str)
    return JobScore(
        fit_score=score,
        keyword_overlap_pct=overlap,
        geo_bucket=geo,
        hard_blockers=tuple(blockers),
        contract_profile=contract,
    )
