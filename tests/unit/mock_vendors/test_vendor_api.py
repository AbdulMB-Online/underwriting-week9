"""Mock vendor HTTP surface: response shapes and fault injection."""

import json
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from mock_vendors.app import create_app
from mock_vendors.scenarios import DEFAULT_DATA_DIR

REPO_ROOT = Path(__file__).resolve().parents[3]

CLEAN = "APP-CLEAN-APPROVE"
JSON_ENDPOINTS = {
    "/property/attributes": {
        "year_built",
        "square_feet",
        "roof_material",
        "roof_age_years",
        "construction_type",
        "replacement_cost",
        "matched_address",
    },
    "/flood/zone": {"zone", "sfha"},
    "/wildfire/score": {"score"},
    "/ppc/lookup": {"ppc_class"},
    "/wind-hail/exposure": {"score", "coastal"},
    "/insurance-score": {"band"},
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as c:
        yield c


def _id(app_id: str = CLEAN) -> dict[str, str]:
    return {"application_id": app_id}


@pytest.mark.parametrize(("path", "fields"), JSON_ENDPOINTS.items())
def test_json_endpoints_return_vendor_envelope_with_expected_fields(
    client: TestClient, path: str, fields: set[str]
) -> None:
    r = client.get(path, params=_id())
    assert r.status_code == 200
    body = r.json()
    assert body["vendor"]
    assert fields <= set(body["result"])


def test_clue_returns_xml_with_no_claims_for_clean_applicant(client: TestClient) -> None:
    r = client.get("/clue/property-claims", params=_id())
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/xml")
    root = ET.fromstring(r.text)
    assert root.tag == "ClueReport"
    assert root.findall("./Claims/Claim") == []


def test_clue_xml_lists_each_claim_with_year_peril_amount(client: TestClient) -> None:
    r = client.get("/clue/property-claims", params=_id("APP-MULTIPLE-PRIOR-CLAIMS"))
    claims = ET.fromstring(r.text).findall("./Claims/Claim")
    assert len(claims) >= 3
    for c in claims:
        assert {"Year", "Peril", "Amount"} <= {child.tag for child in c}


def test_unknown_application_is_404(client: TestClient) -> None:
    assert client.get("/flood/zone", params=_id("APP-NOPE")).status_code == 404


def test_missing_application_id_is_422(client: TestClient) -> None:
    assert client.get("/flood/zone").status_code == 422


def test_scenarios_listing_exposes_ids_and_expected_outcomes(client: TestClient) -> None:
    items = client.get("/scenarios").json()
    assert len(items) >= 14
    assert {"application_id", "key", "expected_outcome"} <= set(items[0])


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_header_injects_latency(client: TestClient) -> None:
    start = time.perf_counter()
    r = client.get("/flood/zone", params=_id(), headers={"X-Mock-Latency-Ms": "120"})
    assert r.status_code == 200
    assert time.perf_counter() - start >= 0.12


def test_header_injects_5xx(client: TestClient) -> None:
    r = client.get("/flood/zone", params=_id(), headers={"X-Mock-Fault": "5xx"})
    assert r.status_code == 503


def test_header_injects_malformed_body(client: TestClient) -> None:
    r = client.get("/flood/zone", params=_id(), headers={"X-Mock-Fault": "malformed"})
    assert r.status_code == 200
    with pytest.raises(ValueError):
        r.json()


def test_malformed_clue_is_not_valid_xml(client: TestClient) -> None:
    r = client.get("/clue/property-claims", params=_id(), headers={"X-Mock-Fault": "malformed"})
    with pytest.raises(ET.ParseError):
        ET.fromstring(r.text)


def test_fixture_declared_malformed_fault_applies_without_headers(client: TestClient) -> None:
    r = client.get("/property/attributes", params=_id("APP-MALFORMED-PROVIDER-RESPONSE"))
    with pytest.raises(ValueError):
        r.json()
    # other vendors for the same application still answer normally
    ok = client.get("/flood/zone", params=_id("APP-MALFORMED-PROVIDER-RESPONSE"))
    assert ok.status_code == 200


def test_fixture_declared_latency_fault_delays_only_that_vendor(client: TestClient) -> None:
    start = time.perf_counter()
    client.get("/flood/zone", params=_id("APP-PROVIDER-TIMEOUT"))
    assert time.perf_counter() - start < 1.0


def test_compose_defines_mock_vendors_service() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text())
    svc = compose["services"]["mock-vendors"]
    assert "build" in svc
    assert svc["healthcheck"]


def _short_latency_app(tmp_path: Path, ms: int) -> TestClient:
    data = json.loads((DEFAULT_DATA_DIR / "clean_approve.json").read_text())
    data["faults"] = {"ppc": {"type": "latency", "ms": ms}}
    (tmp_path / "s.json").write_text(json.dumps(data))
    return TestClient(create_app(tmp_path))


def test_fixture_declared_latency_fault_delays_its_own_vendor(tmp_path: Path) -> None:
    client = _short_latency_app(tmp_path, 150)
    start = time.perf_counter()
    assert client.get("/ppc/lookup", params=_id()).status_code == 200
    assert time.perf_counter() - start >= 0.15


def test_explicit_zero_latency_header_overrides_fixture_latency(tmp_path: Path) -> None:
    client = _short_latency_app(tmp_path, 400)
    start = time.perf_counter()
    client.get("/ppc/lookup", params=_id(), headers={"X-Mock-Latency-Ms": "0"})
    assert time.perf_counter() - start < 0.4


@pytest.mark.parametrize("value", ["5xxx", "latency", "timeout", ""])
def test_unknown_fault_header_is_rejected(client: TestClient, value: str) -> None:
    r = client.get("/flood/zone", params=_id(), headers={"X-Mock-Fault": value})
    assert r.status_code == 422


@pytest.mark.parametrize("value", ["-1", "600001", "abc"])
def test_out_of_range_latency_header_is_rejected(client: TestClient, value: str) -> None:
    r = client.get("/flood/zone", params=_id(), headers={"X-Mock-Latency-Ms": value})
    assert r.status_code == 422


def test_latency_header_cannot_cancel_a_fixture_malformed_fault(client: TestClient) -> None:
    r = client.get(
        "/property/attributes",
        params=_id("APP-MALFORMED-PROVIDER-RESPONSE"),
        headers={"X-Mock-Latency-Ms": "1"},
    )
    with pytest.raises(ValueError):
        r.json()
