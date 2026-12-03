"""Unit tests for `intake_agent`: isolated (FakeLLM only; no DB, graph or other agents)."""

import json
from typing import Any

import pytest
from underwriting.agents.intake import intake_agent

from underwriting.llm import FakeLLM, LLMSchemaError
from underwriting.models.intake import IntakeResult, IssueSeverity, RawApplication

# Hardcoded known input: messy casing/format, roof size and year built missing.
RAW = RawApplication(
    application_id="APP-UNIT-001",
    structured={
        "applicant": {"full_name": "  jordan RIVERA ", "email": "Jordan.Rivera@Example.com"},
        "property": {
            "address": {
                "street": "412 maple ridge dr.",
                "city": "columbus",
                "state": "Ohio",
                "zip_code": "43215",
            },
            "roof_material": "Asphalt Shingle",
            "roof_age_years": 6,
        },
        "coverage": {"dwelling_limit": 380000, "deductible": 1000},
    },
    notes="Agent portal submission; year built and square footage to follow.",
)


def _llm_output(**overrides: Any) -> dict[str, Any]:
    """What a well-behaved model returns for RAW: normalized fields, missing data flagged."""
    out: dict[str, Any] = {
        "application": {
            "application_id": "APP-UNIT-001",
            "applicant": {"full_name": "Jordan Rivera", "email": "jordan.rivera@example.com"},
            "property": {
                "address": {
                    "street": "412 Maple Ridge Dr",
                    "city": "Columbus",
                    "state": "OH",
                    "zip_code": "43215",
                },
                "roof_material": "asphalt shingle",
                "roof_age_years": 6,
            },
            "coverage": {"dwelling_limit": 380000, "deductible": 1000},
        },
        "completeness": 0.8,
        "issues": [
            {"field": "property.year_built", "severity": "WARNING", "message": "Not provided."},
            {"field": "property.square_feet", "severity": "WARNING", "message": "Not provided."},
        ],
    }
    out.update(overrides)
    return out


async def test_normalizes_fields_and_flags_missing() -> None:
    llm = FakeLLM([_llm_output()])

    result = await intake_agent(RAW, llm)

    assert isinstance(result, IntakeResult)
    app = result.application
    assert app.application_id == "APP-UNIT-001"
    assert app.applicant.full_name == "Jordan Rivera"
    assert app.applicant.email == "jordan.rivera@example.com"
    assert app.property.address.state == "OH"
    assert app.property.address.street == "412 Maple Ridge Dr"
    flagged = {i.field for i in result.issues}
    assert {"property.year_built", "property.square_feet"} <= flagged
    assert 0 < result.completeness < 1


async def test_makes_exactly_one_structured_llm_call_with_the_raw_application() -> None:
    llm = FakeLLM([_llm_output()])

    await intake_agent(RAW, llm)

    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call.kind == "structured"
    assert call.output_model is IntakeResult
    assert "APP-UNIT-001" in call.prompt
    assert "412 maple ridge dr." in call.prompt  # raw, un-normalized input reaches the model
    assert "year built and square footage to follow" in call.prompt  # free-text notes too
    assert json.loads(json.dumps(RAW.structured)) == RAW.structured  # input stays plain JSON


async def test_backstop_flags_missing_fields_the_llm_did_not(  # deterministic safety net
) -> None:
    llm = FakeLLM([_llm_output(issues=[], completeness=1.0)])

    result = await intake_agent(RAW, llm)

    by_field = {i.field: i for i in result.issues}
    assert by_field["property.year_built"].severity is IssueSeverity.WARNING
    assert by_field["property.square_feet"].severity is IssueSeverity.WARNING
    assert result.completeness < 1.0


async def test_complete_application_has_no_backstop_issues() -> None:
    out = _llm_output(issues=[], completeness=1.0)
    out["application"]["property"].update(year_built=2005, square_feet=2100)
    llm = FakeLLM([out])

    result = await intake_agent(RAW, llm)

    assert result.issues == []
    assert result.completeness == 1.0


async def test_application_id_comes_from_the_raw_input_not_the_llm() -> None:
    out = _llm_output()
    out["application"]["application_id"] = "APP-HALLUCINATED"
    llm = FakeLLM([out])

    result = await intake_agent(RAW, llm)

    assert result.application.application_id == "APP-UNIT-001"


async def test_invalid_llm_output_raises_schema_error() -> None:
    llm = FakeLLM([{"application": {"application_id": "APP-UNIT-001"}}])

    with pytest.raises(LLMSchemaError):
        await intake_agent(RAW, llm)
