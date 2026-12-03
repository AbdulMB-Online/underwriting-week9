"""Unit tests must not depend on the developer's shell: drop any exported UW_* settings."""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_uw_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [n for n in os.environ if n.startswith("UW_")]:
        monkeypatch.delenv(name)
