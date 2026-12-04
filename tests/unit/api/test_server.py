"""The production app object carries its routes itself, so docs and OpenAPI show them."""

from underwriting.api.server import create


def test_the_production_app_exposes_its_routes_without_starting_up() -> None:
    paths = create().openapi()["paths"]

    assert "/applications" in paths
    assert "/cases/{case_id}" in paths
    assert "/cases/{case_id}/trace" in paths
    assert "/applications/{application_id}/cases" in paths


def test_each_app_has_its_own_routes_and_no_mounts() -> None:
    app = create()

    assert not [r for r in app.routes if type(r).__name__ == "Mount"]
    assert create() is not app
