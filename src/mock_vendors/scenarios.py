"""Fixture-backed scenarios: one JSON file per scenario, keyed by application id."""

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "scenarios"

VENDOR_SECTIONS = (
    "clue",
    "property",
    "flood",
    "wildfire",
    "ppc",
    "wind_hail",
    "insurance_score",
)


class ScenarioDataError(Exception):
    """Scenario fixtures are missing, empty or inconsistent."""


class Scenario(BaseModel):
    """A synthetic application plus the vendor payloads and faults that go with it."""

    model_config = ConfigDict(extra="forbid")

    key: str
    application_id: str
    description: str
    expected_outcome: str
    application: dict[str, Any]
    vendors: dict[str, dict[str, Any]]
    # vendor section -> {"type": "latency" | "malformed" | "5xx", "ms": int}
    faults: dict[str, dict[str, Any]] = {}

    @model_validator(mode="after")
    def _check_vendor_sections(self) -> "Scenario":
        missing = [s for s in VENDOR_SECTIONS if s not in self.vendors]
        if missing:
            raise ValueError(f"scenario {self.key!r} lacks vendor sections: {', '.join(missing)}")
        if not isinstance(self.vendors["clue"].get("claims"), list):
            raise ValueError(f"scenario {self.key!r}: vendors.clue needs a 'claims' list")
        return self


def data_dir() -> Path:
    return Path(os.environ.get("MOCK_VENDORS_DATA_DIR", DEFAULT_DATA_DIR))


def load_scenarios(directory: Path | None = None) -> dict[str, Scenario]:
    """Load every `*.json` scenario in `directory`, keyed by scenario key."""
    root = directory or data_dir()
    if not root.is_dir():
        raise ScenarioDataError(f"scenario directory not found: {root}")
    files = sorted(root.glob("*.json"))
    if not files:
        raise ScenarioDataError(f"no scenario files in {root}")
    scenarios: dict[str, Scenario] = {}
    app_ids: set[str] = set()
    for path in files:
        s = Scenario.model_validate(json.loads(path.read_text()))
        if s.key in scenarios:
            raise ScenarioDataError(f"duplicate key {s.key!r} ({path.name})")
        if s.application_id in app_ids:
            raise ScenarioDataError(f"duplicate application_id {s.application_id!r} ({path.name})")
        scenarios[s.key] = s
        app_ids.add(s.application_id)
    return scenarios
