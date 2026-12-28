"""Unit tests for fetchers.py using httpx.MockTransport (zero live network calls)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from job_radar.fetchers import (
    fetch_all_sources_report,
    fetch_ashby_board_result,
    fetch_greenhouse_board_result,
    fetch_lever_board_result,
    fetch_unsupported_provider,
)


def _mock_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_greenhouse_and_ashby_200_ok() -> None:
    """Greenhouse and Ashby 200 responses map cleanly to normalized job dicts."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "greenhouse" in str(request.url):
            payload = {
                "jobs": [
                    {
                        "id": 1,
                        "title": "Senior Android",
                        "location": {"name": "Remote"},
                        "absolute_url": "https://example.com/1",
                        "updated_at": "2026-01-01T00:00:00Z",
                        "content": "<p>Kotlin</p>",
                    }
                ]
            }
            return httpx.Response(200, json=payload)
        payload = {
            "jobs": [
                {
                    "id": "a1",
                    "title": "Staff Kotlin",
                    "location": "LATAM",
                    "workplaceType": "Remote",
                    "isRemote": True,
                    "isListed": True,
                    "jobUrl": "https://example.com/a1",
                    "publishedAt": "2026-01-02",
                    "descriptionPlain": "Compose",
                }
            ]
        }
        return httpx.Response(200, json=payload)

    async def run() -> None:
        async with _mock_client(handler) as client:
            gh = await fetch_greenhouse_board_result(client, {"name": "Acme", "ats_board_token": "acme"})
            ab = await fetch_ashby_board_result(client, {"name": "Northstar", "ats_board_token": "northstar"})
        assert gh.error is None and len(gh.jobs) == 1 and gh.jobs[0]["jd_raw"] == "Kotlin"
        assert ab.error is None and len(ab.jobs) == 1 and ab.jobs[0]["is_remote"] is True

    asyncio.run(run())


def test_lever_eu_fallback() -> None:
    """Lever falls back to EU endpoint when US endpoint returns 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.eu.lever.co" in str(request.url):
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "l1",
                        "text": "Android Lead",
                        "categories": {"location": "Remote"},
                        "workplaceType": "remote",
                        "hostedUrl": "https://example.com/l1",
                        "descriptionPlain": "KMP",
                    }
                ],
            )
        return httpx.Response(404, text="not found")

    async def run() -> None:
        async with _mock_client(handler) as client:
            res = await fetch_lever_board_result(client, {"name": "Cobalt", "ats_board_token": "cobalt"})
        assert res.error is None and len(res.jobs) == 1 and res.jobs[0]["title"] == "Android Lead"

    asyncio.run(run())


def test_fetcher_handles_429_500_timeout_and_invalid_json() -> None:
    """Typed FetchResult captures 429, 500, timeout, and malformed JSON without silent swallowing."""

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "tok429" in url:
            return httpx.Response(429, text="rate limited")
        if "tok500" in url:
            return httpx.Response(500, text="server error")
        if "toktime" in url:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, text="{invalid-json")

    async def run() -> None:
        async with _mock_client(handler) as client:
            r429 = await fetch_greenhouse_board_result(client, {"name": "A", "ats_board_token": "tok429"})
            r500 = await fetch_greenhouse_board_result(client, {"name": "B", "ats_board_token": "tok500"})
            rtim = await fetch_greenhouse_board_result(client, {"name": "C", "ats_board_token": "toktime"})
            rbad = await fetch_greenhouse_board_result(client, {"name": "D", "ats_board_token": "tokbad"})
        assert r429.error_kind == "rate_limited" and r429.status_code == 429
        assert r500.error_kind == "http_500" and r500.status_code == 500
        assert rtim.error_kind == "timeout"
        assert rbad.error_kind == "invalid_json"

    asyncio.run(run())


def test_unsupported_provider_stub_and_report() -> None:
    """Unsupported ATS providers (e.g., inhire) return explicit typed errors."""

    def handler(request: httpx.Request) -> httpx.Response:
        if "remotar" in str(request.url):
            return httpx.Response(200, json={"data": [{"id": 1, "title": "Android", "description": "Kotlin"}]})
        return httpx.Response(200, json={"jobs": [], "data": []})

    async def run() -> None:
        stub = await fetch_unsupported_provider({"name": "Demo", "ats_provider": "inhire", "ats_board_token": "demo"})
        assert stub.error_kind == "unsupported_provider" and "inhire" in (stub.error or "")
        async with _mock_client(handler) as client:
            report = await fetch_all_sources_report(
                [{"name": "Demo", "ats_provider": "inhire", "ats_board_token": "demo"}],
                client=client,
            )
        assert len(report.jobs) >= 1
        assert any(err.error_kind == "unsupported_provider" for err in report.errors)

    asyncio.run(run())


def test_fetcher_redacts_secrets_in_errors_and_logs(caplog: Any) -> None:
    """FetchResult.error and logger warnings strip query/bot/webhook tokens on network errors."""
    secret = "FETCHER_SECRET_TOK_99"
    tg_url = f"https://api.telegram.org/bot111:{secret}/sendMessage"
    dc_url = f"https://discord.com/api/webhooks/222/{secret}"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"failed {tg_url} and {dc_url} ?key={secret}", request=request)

    async def run() -> None:
        async with _mock_client(handler) as client:
            res = await fetch_greenhouse_board_result(client, {"name": "Acme", "ats_board_token": "tokerr"})
        assert res.error_kind == "transport_error"
        assert res.error is not None and "[REDACTED]" in res.error
        assert secret not in res.error

    with caplog.at_level("WARNING"):
        asyncio.run(run())
    assert secret not in caplog.text
    assert "/bot[REDACTED]/sendMessage" in caplog.text
    assert "/api/webhooks/222/[REDACTED]" in caplog.text
