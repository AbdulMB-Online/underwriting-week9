"""Fixture-backed scenarios: one JSON file per scenario, keyed by application id."""

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synthetic" / "scenarios"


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


def data_dir() -> Path:
    return Path(os.environ.get("MOCK_VENDORS_DATA_DIR", DEFAULT_DATA_DIR))


def load_scenarios(directory: Path | None = None) -> dict[str, Scenario]:
    """Load every `*.json` scenario in `directory`, keyed by scenario key."""
    root = directory or data_dir()
    loaded = [
        Scenario.model_validate(json.loads(p.read_text())) for p in sorted(root.glob("*.json"))
    ]
    return {s.key: s for s in loaded}
