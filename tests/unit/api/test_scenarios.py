"""GET /scenarios: the synthetic applications behind the form's sample picker."""

import json
from pathlib import Path

import pytest

from mock_vendors.scenarios import DEFAULT_DATA_DIR
from tests.unit.api.conftest import Client
from underwriting.models import RawApplication

SCENARIO_FILES = sorted(DEFAULT_DATA_DIR.glob("*.json"))


async def test_scenarios_need_a_session(client: Client) -> None:
    async with client() as http:
        response = await http.get("/scenarios")

    assert response.status_code == 401


@pytest.mark.parametrize("user", ["applicant", "underwriter"])
async def test_any_logged_in_user_gets_every_synthetic_scenario(client: Client, user: str) -> None:
    async with client(user=user) as http:
        response = await http.get("/scenarios")

    assert response.status_code == 200
    body = response.json()
    assert [s["key"] for s in body] == [json.loads(f.read_text())["key"] for f in SCENARIO_FILES]
    assert len(body) >= 10


async def test_a_scenario_is_only_what_the_form_needs(client: Client) -> None:
    """No vendor payloads, no faults and no expected outcome (internal test data)."""
    async with client(user="applicant") as http:
        response = await http.get("/scenarios")

    assert all(set(s) == {"key", "description", "application"} for s in response.json())
    for hidden in ("vendors", "faults", "expected_outcome", "REFER_HUMAN"):
        assert hidden not in response.text


async def test_every_sample_is_a_valid_application_for_the_form(client: Client) -> None:
    async with client(user="applicant") as http:
        scenarios = (await http.get("/scenarios")).json()

    for scenario in scenarios:
        RawApplication.model_validate(scenario["application"])


async def test_the_scenario_directory_can_be_chosen(client: Client, tmp_path: Path) -> None:
    source = json.loads(SCENARIO_FILES[0].read_text())
    (tmp_path / "only.json").write_text(json.dumps(source))
    async with client(user="applicant", scenarios_dir=tmp_path) as http:
        response = await http.get("/scenarios")

    assert [s["key"] for s in response.json()] == [source["key"]]
