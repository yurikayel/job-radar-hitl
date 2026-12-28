"""Repository-wide PII guard using one-way SHA-256 digests (zero literal PII stored)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "dist", "build"}
TEXT_SUFFIXES = {
    ".py",
    ".yaml",
    ".yml",
    ".sql",
    ".md",
    ".toml",
    ".txt",
    ".json",
    ".cfg",
    ".ini",
    "",
}

# Truncated SHA-256 digests of normalized forbidden personal tokens/phrases.
BLOCKED_SINGLE_HASHES = frozenset(
    {
        "138df632fd0de206",
        "333c51fff2580891",
        "457d52a4ac078eee",
        "4ce441ec252e9ce4",
        "4d748ebd71af03a7",
        "55d69a93c1de7295",
        "576ba7c2e4abb718",
        "707ff1c8a83dad59",
        "7eaba0a104722010",
        "883c509a8aea3db4",
        "9a68734ce25939fc",
        "a9a1855f9c7f6ee5",
        "b90f4994c4675589",
        "bfe4b50b88073655",
        "c309191c26ca712c",
        "d3affd33c68b895c",
        "ddf032efca18c9e6",
        "e68ac97117909d0e",
    }
)
BLOCKED_BIGRAM_HASHES = frozenset({"726596500312d9dd"})

ALLOWED_EMAIL_DOMAINS = frozenset({"example.com", "example.org", "example.net"})
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
LOCAL_WORKSPACE_RE = re.compile(r"[a-zA-Z]:[\\/]+project[\\/]+[A-Za-z0-9_-]+")
TAX_ID_FORMAT_RE = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _iter_repo_files() -> list[Path]:
    files: list[Path] = []
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            files.append(path)
    return sorted(files)


def _scan_file(path: Path) -> list[str]:
    rel = path.relative_to(REPO_ROOT).as_posix()
    text = path.read_text(encoding="utf-8", errors="ignore")
    findings: list[str] = []

    tokens = TOKEN_RE.findall(_strip_accents(text).lower())
    for tok in tokens:
        if _digest(tok) in BLOCKED_SINGLE_HASHES:
            findings.append(f"{rel}: blocked token digest {_digest(tok)}")
    for idx in range(len(tokens) - 1):
        bigram = f"{tokens[idx]} {tokens[idx + 1]}"
        if _digest(bigram) in BLOCKED_BIGRAM_HASHES:
            findings.append(f"{rel}: blocked phrase digest {_digest(bigram)}")

    for match in EMAIL_RE.finditer(text):
        domain = match.group(1).lower()
        if domain not in ALLOWED_EMAIL_DOMAINS:
            findings.append(f"{rel}: non-example email domain '{domain}'")
    if LOCAL_WORKSPACE_RE.search(text):
        findings.append(f"{rel}: hardcoded local workspace path detected")
    if TAX_ID_FORMAT_RE.search(text):
        findings.append(f"{rel}: national tax ID pattern detected")
    return findings


def test_no_pii_or_local_paths_in_repo() -> None:
    """Ensure zero personal identifiers, real emails, tax ID strings, or local paths exist."""
    violations: list[str] = []
    for file_path in _iter_repo_files():
        violations.extend(_scan_file(file_path))
    assert violations == [], "PII guard violations:\n" + "\n".join(violations)
