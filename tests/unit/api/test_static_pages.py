"""The UI is static HTML, CSS and JS served by the API: served, secret-free, safe to render."""

import re
from pathlib import Path

import pytest

from tests.api_helpers import (
    APPLICANT_PASSWORD,
    SESSION_SECRET,
    UNDERWRITER_PASSWORD,
)
from tests.unit.api.conftest import Client
from underwriting.api import app as api_app

STATIC_DIR = Path(api_app.__file__).parent / "static"
PAGES = {
    "/": "text/html",
    "/static/applicant.html": "text/html",
    "/static/underwriter.html": "text/html",
    "/static/style.css": "text/css",
    "/static/login.js": "javascript",
    "/static/applicant.js": "javascript",
    "/static/underwriter.js": "javascript",
}
SCRIPTS = ["login.js", "applicant.js", "underwriter.js"]


def _script(name: str) -> str:
    return (STATIC_DIR / name).read_text()


@pytest.mark.parametrize(("path", "content_type"), PAGES.items())
async def test_each_page_and_asset_is_served_without_a_session(
    client: Client, path: str, content_type: str
) -> None:
    async with client() as http:
        response = await http.get(path)

    assert response.status_code == 200
    assert content_type in response.headers["content-type"]
    assert response.text.strip()


async def test_the_index_page_is_a_login_form_that_loads_its_script(client: Client) -> None:
    async with client() as http:
        html = (await http.get("/")).text.lower()

    assert "<form" in html and 'type="password"' in html
    assert "/static/login.js" in html


async def test_no_page_or_script_contains_a_secret(client: Client) -> None:
    async with client() as http:
        texts = [(await http.get(path)).text for path in PAGES]

    everything = "\n".join(texts)
    for secret in (APPLICANT_PASSWORD, UNDERWRITER_PASSWORD, SESSION_SECRET):
        assert secret not in everything
    assert "UW_" not in everything and "api_key" not in everything.lower()


@pytest.mark.parametrize(
    "path",
    [
        "/static/nope.html",
        "/static/../auth.py",
        "/static/%2e%2e/auth.py",
        "/static/..%2fauth.py",
        "/static/__init__.py",
        "/static/",
    ],
)
async def test_only_the_ui_files_are_served_from_static(client: Client, path: str) -> None:
    async with client() as http:
        response = await http.get(path)

    assert response.status_code in (404, 307, 308)
    assert "SessionSigner" not in response.text


def test_scripts_render_data_as_text_never_as_html() -> None:
    """Applicant notes and names reach the underwriter's page: no innerHTML, no document.write."""
    for name in SCRIPTS:
        text = _script(name)
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            assert banned not in text, f"{name} uses {banned}"


def test_the_submit_button_is_disabled_before_the_request_and_restored_after_it() -> None:
    """The endpoint is not idempotent (a second POST makes a second case), so the page guards it."""
    text = _script("applicant.js")

    disabled = re.search(r"\.disabled\s*=\s*true", text)
    post = re.search(r"fetch\(\s*[\"'`]/applications[\"'`]", text)
    finally_block = re.search(r"\bfinally\b", text)
    restored = re.search(r"\.disabled\s*=\s*false", text)

    assert disabled and post and finally_block and restored
    assert disabled.start() < post.start() < finally_block.start() < restored.start()


def test_the_applicant_page_knows_nothing_of_traces_scores_or_models() -> None:
    text = (_script("applicant.js") + (STATIC_DIR / "applicant.html").read_text()).lower()

    for internal in ("/trace", "risk", "escalat", "fallback", "factor", "model"):
        assert internal not in text


def test_the_scripts_talk_to_the_agreed_endpoints() -> None:
    applicant = _script("applicant.js")
    underwriter = _script("underwriter.js")

    for endpoint in ("/applications", "/scenarios", "/cases", "/me", "/auth/logout"):
        assert endpoint in applicant
    for endpoint in ("/cases", "/trace", "/me", "/auth/logout"):
        assert endpoint in underwriter
    assert "/auth/login" in _script("login.js")


def test_the_underwriter_page_shows_the_fallback_model_flag() -> None:
    assert "fallback" in _script("underwriter.js")


# -- error handling in the pages (review findings) ---------------------------------------------


def test_the_underwriter_page_checks_every_response_and_says_when_one_failed() -> None:
    text = _script("underwriter.js")
    html = (STATIC_DIR / "underwriter.html").read_text()

    assert text.count("response.ok") + text.count("Response.ok") >= 2  # list and case detail
    assert "401" in text and "403" in text  # sign in again / not an underwriter
    assert 'id="error"' in html and 'getElementById("error")' in text


def test_the_applicant_page_sends_an_expired_session_to_sign_in_and_names_server_errors() -> None:
    text = _script("applicant.js")

    assert text.count("401") >= 3  # submit, my applications, samples
    assert re.search(r"status\s*>=\s*500", text)
    assert "try again" in text.lower()


def test_clearing_a_prefilled_field_removes_it_from_the_submission() -> None:
    text = _script("applicant.js")

    assert "deletePath" in text
    assert not re.search(r'value\s*===\s*""\s*\)\s*continue', text)
