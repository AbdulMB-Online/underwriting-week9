"""FastAPI app exposing vendor-style endpoints backed by scenario fixtures."""

import asyncio
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import JSONResponse

from mock_vendors.scenarios import Scenario, load_scenarios

# route -> (fixture section, vendor name)
JSON_ROUTES: dict[str, tuple[str, str]] = {
    "/property/attributes": ("property", "property-attributes"),
    "/flood/zone": ("flood", "flood-zone"),
    "/wildfire/score": ("wildfire", "wildfire-risk"),
    "/ppc/lookup": ("ppc", "iso-ppc"),
    "/wind-hail/exposure": ("wind_hail", "wind-hail-exposure"),
    "/insurance-score": ("insurance_score", "insurance-score"),
}

MAX_LATENCY_MS = 600_000
FaultHeader = Annotated[Literal["5xx", "malformed"] | None, Header()]
LatencyHeader = Annotated[int | None, Header(ge=0, le=MAX_LATENCY_MS)]

MALFORMED_JSON = '{"vendor": "truncated", "result": {"zone": '
MALFORMED_XML = "<ClueReport><Claims><Claim><Year>2023</Year>"


def _clue_xml(application_id: str, claims: list[dict[str, Any]]) -> str:
    root = ET.Element("ClueReport", {"applicationId": application_id})
    claims_el = ET.SubElement(root, "Claims")
    for claim in claims:
        el = ET.SubElement(claims_el, "Claim")
        ET.SubElement(el, "Year").text = str(claim["year"])
        ET.SubElement(el, "Peril").text = str(claim["peril"])
        ET.SubElement(el, "Amount").text = str(claim["amount"])
    return ET.tostring(root, encoding="unicode")


def create_app(data_dir: Path | None = None) -> FastAPI:
    scenarios = load_scenarios(data_dir)
    by_app = {s.application_id: s for s in scenarios.values()}
    app = FastAPI(title="Mock underwriting vendors")

    def lookup(application_id: str) -> Scenario:
        if application_id not in by_app:
            raise HTTPException(status_code=404, detail=f"unknown application {application_id}")
        return by_app[application_id]

    async def serve(
        section: str,
        scenario: Scenario,
        fault_header: str | None,
        latency_header: int | None,
        render: Callable[[], Response],
        malformed: Response,
    ) -> Response:
        """Apply injected faults (request headers win over fixture faults), then render."""
        fault = scenario.faults.get(section, {})
        fixture_failure = fault.get("type") if fault.get("type") in ("5xx", "malformed") else None
        fixture_delay = fault.get("ms", 0) if fault.get("type") == "latency" else 0
        fault_type = fault_header or fixture_failure
        delay_ms = latency_header if latency_header is not None else fixture_delay
        if delay_ms:
            await asyncio.sleep(delay_ms / 1000)
        if fault_type == "5xx":
            raise HTTPException(status_code=503, detail="vendor unavailable")
        if fault_type == "malformed":
            return malformed
        return render()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/scenarios")
    def list_scenarios() -> list[dict[str, str]]:
        return [
            {
                "key": s.key,
                "application_id": s.application_id,
                "expected_outcome": s.expected_outcome,
                "description": s.description,
            }
            for s in scenarios.values()
        ]

    @app.get("/clue/property-claims")
    async def clue(
        application_id: str = Query(...),
        x_mock_fault: FaultHeader = None,
        x_mock_latency_ms: LatencyHeader = None,
    ) -> Response:
        scenario = lookup(application_id)
        xml = _clue_xml(application_id, scenario.vendors["clue"]["claims"])
        return await serve(
            "clue",
            scenario,
            x_mock_fault,
            x_mock_latency_ms,
            lambda: Response(xml, media_type="application/xml"),
            Response(MALFORMED_XML, media_type="application/xml"),
        )

    def register(path: str, section: str, vendor: str) -> None:
        async def endpoint(
            application_id: str = Query(...),
            x_mock_fault: FaultHeader = None,
            x_mock_latency_ms: LatencyHeader = None,
        ) -> Response:
            scenario = lookup(application_id)
            return await serve(
                section,
                scenario,
                x_mock_fault,
                x_mock_latency_ms,
                lambda: JSONResponse({"vendor": vendor, "result": scenario.vendors[section]}),
                Response(MALFORMED_JSON, media_type="application/json"),
            )

        app.add_api_route(path, endpoint, methods=["GET"], name=section)

    for path, (section, vendor) in JSON_ROUTES.items():
        register(path, section, vendor)
    return app


app = create_app()
