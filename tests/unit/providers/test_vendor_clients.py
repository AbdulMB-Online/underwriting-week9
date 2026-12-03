"""Unit tests for the httpx provider clients, run against the in-process mock vendor app."""

import httpx
import pytest

from mock_vendors.app import create_app
from underwriting.models.enrichment import SourceStatus
from underwriting.providers import VendorClients

APP_ID = "APP-UNDISCLOSED-CLAIM"
BASE = "http://vendors"
SOURCES = {"clue", "property", "flood", "wildfire", "ppc", "wind_hail", "insurance_score"}


def _asgi() -> httpx.ASGITransport:
    return httpx.ASGITransport(app=create_app())


def _clients(transport: httpx.AsyncBaseTransport, **kw: float) -> VendorClients:
    http = httpx.AsyncClient(transport=transport, base_url=BASE)
    return VendorClients(http, max_attempts=2, retry_backoff_s=0, **kw)


class _Faulty(httpx.AsyncBaseTransport):
    """Delegates to the mock app, but serves `path` with `respond` instead."""

    def __init__(self, path: str, respond: httpx.Response) -> None:
        self._inner = _asgi()
        self._path = path
        self._respond = respond
        self.hits = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == self._path:
            self.hits += 1
            return self._respond
        return await self._inner.handle_async_request(request)


async def test_fetch_all_returns_every_source_ok_with_raw_body() -> None:
    results = await _clients(_asgi()).fetch_all(APP_ID)

    assert {r.source for r in results} == SOURCES
    assert all(r.status is SourceStatus.OK for r in results)
    assert all(r.raw and r.latency_ms is not None for r in results)
    by = {r.source: r for r in results}
    assert by["flood"].payload["zone"] == "X"
    assert by["clue"].payload["claims"] == [{"year": 2023, "peril": "WATER", "amount": 31000}]


async def test_server_error_is_retried_then_marked_failed_without_raising() -> None:
    transport = _Faulty("/flood/zone", httpx.Response(503, text="down"))
    results = await _clients(transport).fetch_all(APP_ID)

    by = {r.source: r for r in results}
    assert transport.hits == 2  # max_attempts
    assert by["flood"].status is SourceStatus.FAILED
    assert by["flood"].payload is None and by["flood"].error
    assert by["wildfire"].status is SourceStatus.OK  # one vendor down does not stop the rest


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/flood/zone", '{"vendor": "truncated", "result": {"zone": '),
        ("/clue/property-claims", "<ClueReport><Claims>"),
    ],
)
async def test_malformed_body_is_failed_and_raw_kept(path: str, body: str) -> None:
    transport = _Faulty(path, httpx.Response(200, text=body))
    results = await _clients(transport).fetch_all(APP_ID)

    bad = next(r for r in results if r.status is SourceStatus.FAILED)
    assert bad.raw == body
    assert transport.hits == 1  # malformed is not retried


async def test_unknown_application_is_missing_not_failed() -> None:
    transport = _Faulty("/ppc/lookup", httpx.Response(404, json={"detail": "unknown"}))
    results = await _clients(transport).fetch_all(APP_ID)

    assert transport.hits == 1  # no retry: the vendor answered
    assert next(r for r in results if r.source == "ppc").status is SourceStatus.MISSING


async def test_other_client_error_is_failed_and_not_retried() -> None:
    transport = _Faulty("/ppc/lookup", httpx.Response(403, json={"detail": "forbidden"}))
    results = await _clients(transport).fetch_all(APP_ID)

    assert transport.hits == 1
    assert next(r for r in results if r.source == "ppc").status is SourceStatus.FAILED


@pytest.mark.parametrize("status", [408, 429])
async def test_timeout_and_rate_limit_responses_are_retried(status: int) -> None:
    transport = _Faulty("/ppc/lookup", httpx.Response(status))
    results = await _clients(transport).fetch_all(APP_ID)

    assert transport.hits == 2
    assert next(r for r in results if r.source == "ppc").status is SourceStatus.FAILED
