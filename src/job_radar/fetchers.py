"""Async pollers for public ATS APIs and remote/LATAM job boards with typed error reporting."""

from __future__ import annotations

import asyncio
import datetime
import html
import logging
import re
from collections.abc import Awaitable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .llm import redact_secrets

logger = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": "job-radar-hitl/0.1 (public ATS API reader; no auto-apply)",
    "Accept": "application/json, */*",
}
SUPPORTED_ATS_PROVIDERS = ("greenhouse", "lever", "ashby")


@dataclass(frozen=True)
class FetchResult:
    """Typed outcome for a single ATS or job-board source poll."""

    source: str
    jobs: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    error_kind: str | None = None
    status_code: int | None = None


@dataclass(frozen=True)
class FetchReport:
    """Aggregated jobs and per-source diagnostics from a discovery scan."""

    jobs: list[dict[str, Any]]
    results: list[FetchResult]

    @property
    def errors(self) -> list[FetchResult]:
        """Return only failed source fetch results."""
        return [result for result in self.results if result.error is not None]


def clean_html(raw: str | None) -> str:
    """Strip HTML tags and collapse whitespace cleanly."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _epoch_to_iso(val: Any) -> str:
    if isinstance(val, (int, float)):
        return datetime.datetime.fromtimestamp(val, datetime.UTC).strftime("%Y-%m-%d")
    return str(val or "")[:10]


async def _get_json_checked(client: httpx.AsyncClient, url: str, source: str) -> tuple[Any, FetchResult | None]:
    safe_url = redact_secrets(url)
    try:
        resp = await client.get(url, headers=HEADERS, timeout=10.0)
        resp.raise_for_status()
        return resp.json(), None
    except httpx.TimeoutException as exc:
        safe_err = redact_secrets(str(exc))
        logger.warning("Timeout fetching %s (%s): %s", source, safe_url, safe_err)
        return None, FetchResult(source=source, error=safe_err, error_kind="timeout")
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        kind = "rate_limited" if code == 429 else f"http_{code}"
        logger.warning("HTTP %s fetching %s (%s)", code, source, safe_url)
        return None, FetchResult(source=source, error=f"HTTP {code}", error_kind=kind, status_code=code)
    except ValueError as exc:
        safe_err = redact_secrets(str(exc))
        logger.warning("Invalid JSON from %s (%s): %s", source, safe_url, safe_err)
        return None, FetchResult(source=source, error=f"Invalid JSON: {safe_err}", error_kind="invalid_json")
    except httpx.HTTPError as exc:
        safe_err = redact_secrets(str(exc))
        logger.warning("HTTP transport error fetching %s (%s): %s", source, safe_url, safe_err)
        return None, FetchResult(source=source, error=safe_err, error_kind="transport_error")


def _map_greenhouse_job(company: dict[str, Any], token: str, raw: dict[str, Any]) -> dict[str, Any]:
    loc_name = (raw.get("location") or {}).get("name", "")
    return {
        "company": company["name"],
        "board_token": token,
        "external_job_id": str(raw.get("id", "")),
        "title": raw.get("title", ""),
        "location": loc_name,
        "is_remote": "remote" in loc_name.lower(),
        "apply_url": raw.get("absolute_url", ""),
        "source_channel": "direct_ats",
        "posted_at": str(raw.get("updated_at") or "")[:10],
        "jd_raw": clean_html(raw.get("content")),
    }


async def fetch_greenhouse_board_result(client: httpx.AsyncClient, company: dict[str, Any]) -> FetchResult:
    """Fetch Greenhouse jobs and return typed FetchResult."""
    token = company["ats_board_token"]
    source = f"greenhouse:{token}"
    url = f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"
    data, err = await _get_json_checked(client, url, source)
    if err is not None:
        return err
    if not isinstance(data, dict):
        return FetchResult(source=source, error="Unexpected JSON payload", error_kind="invalid_payload")
    jobs = [_map_greenhouse_job(company, token, j) for j in data.get("jobs", [])]
    return FetchResult(source=source, jobs=jobs)


async def fetch_greenhouse_board(client: httpx.AsyncClient, company: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch open jobs from a company's public Greenhouse board."""
    return (await fetch_greenhouse_board_result(client, company)).jobs


def _map_lever_job(company: dict[str, Any], site: str, raw: dict[str, Any]) -> dict[str, Any]:
    loc = (raw.get("categories") or {}).get("location", "")
    wp = str(raw.get("workplaceType") or "")
    lists_txt = " ".join(
        f"{lst.get('text', '')} {clean_html(lst.get('content', ''))}" for lst in (raw.get("lists") or [])
    )
    created = raw.get("createdAt")
    return {
        "company": company["name"],
        "board_token": site,
        "external_job_id": str(raw.get("id", "")),
        "title": raw.get("text", ""),
        "location": f"{loc} ({wp})".strip(),
        "is_remote": wp.lower() == "remote" or "remote" in loc.lower(),
        "apply_url": raw.get("hostedUrl", ""),
        "source_channel": "direct_ats",
        "posted_at": _epoch_to_iso(created / 1000) if created else "",
        "jd_raw": f"{clean_html(raw.get('descriptionPlain') or raw.get('description'))} {lists_txt}".strip(),
    }


async def fetch_lever_board_result(client: httpx.AsyncClient, company: dict[str, Any]) -> FetchResult:
    """Fetch Lever US with EU fallback and return typed FetchResult."""
    site = company["ats_board_token"]
    source = f"lever:{site}"
    last_err: FetchResult | None = None
    for base in ("https://api.lever.co/v0/postings", "https://api.eu.lever.co/v0/postings"):
        data, err = await _get_json_checked(client, f"{base}/{site}?mode=json", source)
        if err is not None:
            last_err = err
            continue
        if isinstance(data, list):
            return FetchResult(source=source, jobs=[_map_lever_job(company, site, j) for j in data])
        last_err = FetchResult(source=source, error="Unexpected JSON payload", error_kind="invalid_payload")
    return last_err or FetchResult(source=source, error="No response", error_kind="empty")


async def fetch_lever_board(client: httpx.AsyncClient, company: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch open jobs from Lever US with EU endpoint fallback."""
    return (await fetch_lever_board_result(client, company)).jobs


def _map_ashby_job(company: dict[str, Any], board: str, raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "company": company["name"],
        "board_token": board,
        "external_job_id": str(raw.get("id", "")),
        "title": raw.get("title", ""),
        "location": f"{raw.get('location', '')} ({raw.get('workplaceType', '')})".strip(),
        "is_remote": bool(raw.get("isRemote")),
        "apply_url": raw.get("jobUrl", ""),
        "source_channel": "direct_ats",
        "posted_at": str(raw.get("publishedAt") or "")[:10],
        "jd_raw": clean_html(raw.get("descriptionHtml") or raw.get("descriptionPlain")),
    }


async def fetch_ashby_board_result(client: httpx.AsyncClient, company: dict[str, Any]) -> FetchResult:
    """Fetch listed Ashby jobs and return typed FetchResult."""
    board = company["ats_board_token"]
    source = f"ashby:{board}"
    url = f"https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true"
    data, err = await _get_json_checked(client, url, source)
    if err is not None:
        return err
    if not isinstance(data, dict):
        return FetchResult(source=source, error="Unexpected JSON payload", error_kind="invalid_payload")
    jobs = [_map_ashby_job(company, board, j) for j in data.get("jobs", []) if j.get("isListed") is not False]
    return FetchResult(source=source, jobs=jobs)


async def fetch_ashby_board(client: httpx.AsyncClient, company: dict[str, Any]) -> list[dict[str, Any]]:
    """Fetch listed open jobs from a company's public Ashby job board."""
    return (await fetch_ashby_board_result(client, company)).jobs


async def fetch_unsupported_provider(company: dict[str, Any]) -> FetchResult:
    """Explicit stub for unsupported ATS providers (e.g. 'inhire')."""
    provider = str(company.get("ats_provider") or "unknown")
    token = str(company.get("ats_board_token") or "")
    supported = ", ".join(SUPPORTED_ATS_PROVIDERS)
    msg = f"Unsupported ATS provider '{provider}'. Supported providers: {supported}."
    logger.warning("%s (company=%s)", msg, company.get("name", ""))
    return FetchResult(source=f"{provider}:{token}", error=msg, error_kind="unsupported_provider")


def _map_remotar_job(raw: dict[str, Any]) -> dict[str, Any]:
    company_obj = raw.get("company")
    comp = company_obj.get("name", "") if isinstance(company_obj, dict) else ""
    return {
        "company": comp or "Remotar Partner",
        "board_token": None,
        "external_job_id": str(raw.get("id", "")),
        "title": raw.get("title", ""),
        "location": f"Brazil ({raw.get('type') or 'remote'})",
        "is_remote": True,
        "apply_url": raw.get("externalLink") or f"https://remotar.com.br/job/{raw.get('id', '')}",
        "source_channel": "remotar",
        "posted_at": str(raw.get("createdAt") or "")[:10],
        "jd_raw": clean_html(raw.get("description")),
    }


def _map_himalayas_job(raw: dict[str, Any]) -> dict[str, Any]:
    locs = raw.get("locationRestrictions") or []
    return {
        "company": raw.get("companyName", ""),
        "board_token": None,
        "external_job_id": str(raw.get("guid") or ""),
        "title": raw.get("title", ""),
        "location": ", ".join(locs) if locs else "Worldwide",
        "is_remote": True,
        "apply_url": raw.get("applicationLink") or raw.get("guid") or "",
        "source_channel": "himalayas",
        "posted_at": _epoch_to_iso(raw.get("pubDate")),
        "jd_raw": clean_html(raw.get("description") or raw.get("excerpt")),
    }


def _map_jobicy_job(raw: dict[str, Any]) -> dict[str, Any]:
    return {
        "company": raw.get("companyName", ""),
        "board_token": None,
        "external_job_id": str(raw.get("id", "")),
        "title": raw.get("jobTitle", ""),
        "location": raw.get("jobGeo", "") or "Worldwide",
        "is_remote": True,
        "apply_url": raw.get("url", ""),
        "source_channel": "jobicy",
        "posted_at": str(raw.get("pubDate") or "")[:10],
        "jd_raw": clean_html(raw.get("jobDescription") or raw.get("jobExcerpt")),
    }


def _map_getonboard_job(raw: dict[str, Any]) -> dict[str, Any]:
    attr = raw.get("attributes", {})
    countries = ", ".join(attr.get("countries") or [])
    comp = ((attr.get("company") or {}).get("data") or {}).get("id", "GetOnBoard Company")
    return {
        "company": str(comp),
        "board_token": None,
        "external_job_id": str(raw.get("id", "")),
        "title": attr.get("title", ""),
        "location": f"{countries} ({attr.get('remote_modality', '')})".strip(),
        "is_remote": bool(attr.get("remote")),
        "apply_url": (raw.get("links") or {}).get("public_url", ""),
        "source_channel": "getonboard",
        "posted_at": _epoch_to_iso(attr.get("published_at")),
        "jd_raw": clean_html(attr.get("description")),
    }


async def _fetch_multi_query(
    client: httpx.AsyncClient,
    source: str,
    urls: list[str],
    list_key: str,
    mapper: Any,
) -> FetchResult:
    jobs: list[dict[str, Any]] = []
    last_err: FetchResult | None = None
    for url in urls:
        data, err = await _get_json_checked(client, url, source)
        if err is not None:
            last_err = err
            continue
        if isinstance(data, dict):
            jobs.extend(mapper(j) for j in data.get(list_key, []))
    if not jobs and last_err is not None:
        return last_err
    return FetchResult(source=source, jobs=jobs)


async def fetch_remotar(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    """Fetch Android/Kotlin remote jobs from Remotar Brazil public API."""
    urls = [f"https://api.remotar.com.br/jobs?search={q}&page=1" for q in ("android", "kotlin")]
    return (await _fetch_multi_query(client, "remotar", urls, "data", _map_remotar_job)).jobs


async def fetch_himalayas(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    """Fetch remote Android/Kotlin jobs from Himalayas public API."""
    urls = [
        f"https://himalayas.app/jobs/api/search?q={q.replace(' ', '+')}&limit=35"
        for q in ("Senior Android", "Kotlin Android")
    ]
    return (await _fetch_multi_query(client, "himalayas", urls, "jobs", _map_himalayas_job)).jobs


async def fetch_jobicy(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    """Fetch remote Android jobs from Jobicy public API."""
    urls = ["https://jobicy.com/api/v2/remote-jobs?count=50&tag=android"]
    return (await _fetch_multi_query(client, "jobicy", urls, "jobs", _map_jobicy_job)).jobs


async def fetch_getonboard(client: httpx.AsyncClient) -> list[dict[str, Any]]:
    """Fetch remote/LATAM Android & Kotlin jobs from Get on Board API."""
    urls = [f"https://www.getonbrd.com/api/v0/search/jobs?query={q}&per_page=25" for q in ("android", "kotlin")]
    return (await _fetch_multi_query(client, "getonboard", urls, "data", _map_getonboard_job)).jobs


def _build_source_tasks(
    client: httpx.AsyncClient, companies: list[dict[str, Any]], sem: asyncio.Semaphore
) -> list[Any]:
    provider_map = {
        "greenhouse": fetch_greenhouse_board_result,
        "lever": fetch_lever_board_result,
        "ashby": fetch_ashby_board_result,
    }

    async def bounded(coro: Awaitable[FetchResult]) -> FetchResult:
        async with sem:
            return await coro

    tasks = [
        bounded(
            _fetch_multi_query(
                client,
                "remotar",
                [f"https://api.remotar.com.br/jobs?search={q}&page=1" for q in ("android", "kotlin")],
                "data",
                _map_remotar_job,
            )
        ),
        bounded(
            _fetch_multi_query(
                client,
                "himalayas",
                [
                    f"https://himalayas.app/jobs/api/search?q={q.replace(' ', '+')}&limit=35"
                    for q in ("Senior Android", "Kotlin Android")
                ],
                "jobs",
                _map_himalayas_job,
            )
        ),
        bounded(
            _fetch_multi_query(
                client,
                "jobicy",
                ["https://jobicy.com/api/v2/remote-jobs?count=50&tag=android"],
                "jobs",
                _map_jobicy_job,
            )
        ),
        bounded(
            _fetch_multi_query(
                client,
                "getonboard",
                [f"https://www.getonbrd.com/api/v0/search/jobs?query={q}&per_page=25" for q in ("android", "kotlin")],
                "data",
                _map_getonboard_job,
            )
        ),
    ]
    for comp in companies:
        provider = comp.get("ats_provider") or ""
        if not comp.get("ats_board_token"):
            continue
        fn = provider_map.get(provider)
        tasks.append(bounded(fn(client, comp)) if fn else bounded(fetch_unsupported_provider(comp)))
    return tasks


async def fetch_all_sources_report(
    companies: list[dict[str, Any]],
    client: httpx.AsyncClient | None = None,
) -> FetchReport:
    """Run all ATS and remote-board pollers and return jobs plus per-source error diagnostics."""
    sem = asyncio.Semaphore(15)
    if client is not None:
        results = await asyncio.gather(*_build_source_tasks(client, companies, sem))
    else:
        async with httpx.AsyncClient(follow_redirects=True) as owned:
            results = await asyncio.gather(*_build_source_tasks(owned, companies, sem))
    jobs = [job for result in results for job in result.jobs]
    return FetchReport(jobs=jobs, results=list(results))


async def fetch_all_sources(companies: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run all ATS and remote-board pollers concurrently and return collected jobs."""
    report = await fetch_all_sources_report(companies)
    if report.errors:
        logger.warning("Scan completed with %d source error(s).", len(report.errors))
    return report.jobs
