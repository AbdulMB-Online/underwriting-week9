"""The production app object carries its routes itself, so docs and OpenAPI show them."""

from pathlib import Path

import pytest
from underwriting.api.auth import AuthConfigError

from tests.api_helpers import (
    APPLICANT_PASSWORD,
    SESSION_SECRET,
    UNDERWRITER_PASSWORD,
)
from underwriting.api.server import create

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def ui_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> pytest.MonkeyPatch:
    """The UW_* settings the UI needs, with no `.env` in sight."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UW_SESSION_SECRET", SESSION_SECRET)
    monkeypatch.setenv("UW_APPLICANT_PASSWORD", APPLICANT_PASSWORD)
    monkeypatch.setenv("UW_UNDERWRITER_PASSWORD", UNDERWRITER_PASSWORD)
    return monkeypatch


def test_the_production_app_exposes_its_routes_without_starting_up(ui_env: object) -> None:
    paths = create().openapi()["paths"]

    assert "/applications" in paths
    assert "/cases/{case_id}" in paths
    assert "/cases/{case_id}/trace" in paths
    assert "/applications/{application_id}/cases" in paths
    for added in ("/auth/login", "/auth/logout", "/me", "/cases", "/scenarios", "/health"):
        assert added in paths


def test_each_app_has_its_own_routes_and_no_mounts(ui_env: object) -> None:
    app = create()

    assert not [r for r in app.routes if type(r).__name__ == "Mount"]
    assert create() is not app


@pytest.mark.parametrize(
    "missing", ["UW_SESSION_SECRET", "UW_APPLICANT_PASSWORD", "UW_UNDERWRITER_PASSWORD"]
)
def test_the_app_refuses_to_start_without_its_secret_or_passwords(
    ui_env: pytest.MonkeyPatch, missing: str
) -> None:
    ui_env.delenv(missing)

    with pytest.raises(AuthConfigError, match=missing):
        create()


def test_a_session_secret_in_a_dotenv_file_is_enough(
    ui_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ui_env.delenv("UW_SESSION_SECRET")
    (tmp_path / ".env").write_text(f"UW_SESSION_SECRET={SESSION_SECRET}\n")

    assert "/me" in create().openapi()["paths"]


def test_env_example_documents_the_login_settings_without_values() -> None:
    lines = (ROOT / ".env.example").read_text().splitlines()

    for name in ("UW_APPLICANT_PASSWORD", "UW_UNDERWRITER_PASSWORD", "UW_SESSION_SECRET"):
        entries = [ln for ln in lines if ln.lstrip("# ").startswith(f"{name}=")]
        assert entries, f"{name} is not documented in .env.example"
        assert all(ln.split("=", 1)[1].strip() == "" for ln in entries), f"{name} has a value"
