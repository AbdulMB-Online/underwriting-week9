"""httpx clients for the vendor APIs: concurrent fetch, retry on transient failure, raw capture.

A real vendor means a different base URL, credentials and parser; callers only see
`ProviderResult`. A failing vendor never raises: it comes back as FAILED (outage, bad
response) or MISSING (the vendor has no record), so the rest of the enrichment can proceed.
"""

import asyncio
import json
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import httpx

from underwriting.models.enrichment import SourceStatus


@dataclass(frozen=True)
class ProviderResult:
    source: str
    status: SourceStatus
    payload: Any | None = None
    raw: str | None = None
    latency_ms: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class _Endpoint:
    source: str
    path: str
    xml: bool = False


# Transient client-side statuses worth retrying (request timeout, rate limit).
_RETRYABLE = frozenset({408, 429})

ENDPOINTS: tuple[_Endpoint, ...] = (
    _Endpoint("clue", "/clue/property-claims", xml=True),
    _Endpoint("property", "/property/attributes"),
    _Endpoint("flood", "/flood/zone"),
    _Endpoint("wildfire", "/wildfire/score"),
    _Endpoint("ppc", "/ppc/lookup"),
    _Endpoint("wind_hail", "/wind-hail/exposure"),
    _Endpoint("insurance_score", "/insurance-score"),
)


def _parse_clue(text: str) -> dict[str, Any]:
    root = ET.fromstring(text)  # noqa: S314 - our own vendor service, not untrusted XML source
    claims = [
        {
            "year": int(el.findtext("Year", "")),
            "peril": el.findtext("Peril", "").strip(),
            "amount": int(el.findtext("Amount", "")),
        }
        for el in root.findall("./Claims/Claim")
    ]
    return {"claims": claims}


def _parse_json(text: str) -> dict[str, Any]:
    body = json.loads(text)
    result = body["result"]
    if not isinstance(result, dict):
        raise ValueError("vendor result is not an object")
    return result


class VendorClients:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        max_attempts: int = 3,
        retry_backoff_s: float = 0.2,
    ) -> None:
        self._http = http
        self._max_attempts = max(1, max_attempts)
        self._backoff = retry_backoff_s

    async def fetch_all(self, application_id: str) -> list[ProviderResult]:
        return list(await asyncio.gather(*(self._fetch(e, application_id) for e in ENDPOINTS)))

    async def _fetch(self, endpoint: _Endpoint, application_id: str) -> ProviderResult:
        started = time.perf_counter()
        error = "no attempt made"
        raw: str | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = await self._http.get(
                    endpoint.path, params={"application_id": application_id}
                )
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
            else:
                raw = response.text
                if response.status_code in _RETRYABLE or response.status_code >= 500:
                    error = f"HTTP {response.status_code}"
                elif response.status_code == 404:
                    return ProviderResult(
                        endpoint.source,
                        SourceStatus.MISSING,
                        raw=raw,
                        latency_ms=_ms(started),
                        error="HTTP 404: vendor has no record",
                    )
                elif response.status_code >= 400:
                    return self._failed(endpoint, started, raw, f"HTTP {response.status_code}")
                else:
                    try:
                        payload = (_parse_clue if endpoint.xml else _parse_json)(raw)
                    except (ValueError, KeyError, TypeError, ET.ParseError) as exc:
                        return self._failed(endpoint, started, raw, f"malformed response: {exc}")
                    return ProviderResult(
                        endpoint.source,
                        SourceStatus.OK,
                        payload=payload,
                        raw=raw,
                        latency_ms=_ms(started),
                    )
            if attempt < self._max_attempts:
                await asyncio.sleep(self._backoff * attempt)
        return self._failed(endpoint, started, raw, error)

    @staticmethod
    def _failed(endpoint: _Endpoint, started: float, raw: str | None, error: str) -> ProviderResult:
        return ProviderResult(
            endpoint.source, SourceStatus.FAILED, raw=raw, latency_ms=_ms(started), error=error
        )


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000
