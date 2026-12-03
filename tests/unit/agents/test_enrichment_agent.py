"""Unit tests for `enrichment_agent`: providers stubbed over the mock app, FakeLLM, no DB/graph."""

from typing import Any

import httpx
import pytest

from mock_vendors.app import create_app
from underwriting.agents.enrichment import enrichment_agent
from underwriting.llm import FakeLLM, LLMSchemaError
from underwriting.models.enrichment import SourceStatus
from underwriting.models.intake import NormalizedApplication
from underwriting.providers import VendorClients

# Hardcoded known input: applicant discloses no claims, but C.L.U.E. shows a $31k water claim.
APP = NormalizedApplication.model_validate(
    {
        "application_id": "APP-UNDISCLOSED-CLAIM",
        "applicant": {"full_name": "Jordan Rivera"},
        "property": {
            "address": {
                "street": "412 Maple Ridge Dr",
                "city": "Columbus",
                "state": "OH",
                "zip_code": "43215",
            },
            "year_built": 2005,
            "square_feet": 2100,
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
        "self_disclosed_claims": [],
    }
)

CLAIM_DISCREPANCY = {
    "field": "claims",
    "self_reported": "none",
    "vendor_value": "2023 WATER $31,000",
    "resolution": "Undisclosed vendor claim; treat vendor record as authoritative and refer.",
}


def _providers(transport: httpx.AsyncBaseTransport | None = None) -> VendorClients:
    http = httpx.AsyncClient(
        transport=transport or httpx.ASGITransport(app=create_app()), base_url="http://vendors"
    )
    return VendorClients(http, max_attempts=1, retry_backoff_s=0)


class _Down(httpx.AsyncBaseTransport):
    """Mock app, except `/flood/zone` answers 503."""

    def __init__(self) -> None:
        self._inner = httpx.ASGITransport(app=create_app())

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/flood/zone":
            return httpx.Response(503)
        return await self._inner.handle_async_request(request)


def _llm(*discrepancies: dict[str, Any]) -> FakeLLM:
    return FakeLLM([{"discrepancies": list(discrepancies)}])


async def test_enriches_from_vendors_and_reconciles_undisclosed_claim() -> None:
    llm = _llm(CLAIM_DISCREPANCY)

    result = await enrichment_agent(APP, llm, _providers())

    p = result.profile
    assert (p.flood_zone, p.wildfire_score, p.ppc_class) == ("X", 5, 3)
    assert p.replacement_cost == 395000 and p.insurance_score_band == "EXCELLENT"
    assert [(c.year, c.peril, c.amount) for c in p.vendor_claims] == [(2023, "WATER", 31000)]
    assert [d.field for d in p.discrepancies] == ["claims"]
    assert p.data_gaps == []
    assert {s.source for s in p.provenance} >= {"clue", "property", "flood"}
    assert all(s.status is SourceStatus.OK for s in p.provenance)
    assert len(llm.calls) == 1
    assert "WATER" in llm.calls[0].prompt  # the model saw the vendor claim


async def test_raw_responses_are_returned_for_storage_and_referenced_by_provenance() -> None:
    result = await enrichment_agent(APP, _llm(CLAIM_DISCREPANCY), _providers())

    raw = {r.source: r.raw for r in result.raw_responses}
    assert "<Claim>" in raw["clue"] and '"zone"' in raw["flood"]
    refs = {s.source: s.response_ref for s in result.profile.provenance}
    assert refs["clue"] and refs["clue"] == next(
        r.ref for r in result.raw_responses if r.source == "clue"
    )


async def test_missing_claim_discrepancy_is_added_when_llm_misses_it() -> None:
    result = await enrichment_agent(APP, _llm(), _providers())

    fields = [d.field for d in result.profile.discrepancies]
    assert "claims" in fields


async def test_failed_provider_becomes_data_gap_and_agent_still_completes() -> None:
    result = await enrichment_agent(APP, _llm(CLAIM_DISCREPANCY), _providers(_Down()))

    p = result.profile
    assert p.flood_zone is None
    assert "flood_zone" in p.data_gaps
    flood = next(s for s in p.provenance if s.source == "flood")
    assert flood.status is SourceStatus.FAILED
    assert p.wildfire_score == 5  # other vendors unaffected


async def test_roof_age_mismatch_is_recorded_as_discrepancy() -> None:
    app = APP.model_copy(update={"property": APP.property.model_copy(update={"roof_age_years": 2})})
    result = await enrichment_agent(app, _llm(CLAIM_DISCREPANCY), _providers())

    assert result.profile.vendor_roof_age_years == 6
    assert "roof_age_years" in [d.field for d in result.profile.discrepancies]


async def test_llm_schema_error_propagates() -> None:
    llm = FakeLLM([{"discrepancies": "not-a-list"}])
    with pytest.raises(LLMSchemaError):
        await enrichment_agent(APP, llm, _providers())
