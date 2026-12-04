"""Login, logout and /me: a signed, HTTP-only session cookie; no secrets in or around responses."""

import logging
import threading
from typing import Any

import httpx
import pytest

from tests.api_helpers import (
    APPLICANT_PASSWORD,
    PASSWORDS,
    SESSION_SECRET,
    UNDERWRITER_PASSWORD,
    login,
    make_auth_config,
)
from tests.unit.api.conftest import Client
from underwriting.api.auth import SESSION_COOKIE, User, Users

BAD_LOGINS = [
    ("applicant", "wrong-password"),
    ("applicant", UNDERWRITER_PASSWORD),
    ("applicant", ""),
    ("nobody", APPLICANT_PASSWORD),
]


async def test_the_right_password_starts_a_session(client: Client) -> None:
    async with client() as http:
        response = await http.post(
            "/auth/login", json={"username": "applicant", "password": APPLICANT_PASSWORD}
        )
        me = await http.get("/me")

    assert response.status_code == 200
    assert response.json() == {"username": "applicant", "role": "applicant"}
    assert SESSION_COOKIE in response.cookies
    assert me.status_code == 200
    assert me.json() == {"username": "applicant", "role": "applicant"}


async def test_the_underwriter_logs_in_with_their_own_role(client: Client) -> None:
    async with client(user="underwriter") as http:
        me = await http.get("/me")

    assert me.json() == {"username": "underwriter", "role": "underwriter"}


@pytest.mark.parametrize(("username", "password"), BAD_LOGINS)
async def test_a_wrong_password_or_unknown_user_is_401_and_sets_no_cookie(
    client: Client, username: str, password: str
) -> None:
    async with client() as http:
        response = await http.post("/auth/login", json={"username": username, "password": password})
        me = await http.get("/me")

    assert response.status_code == 401
    assert "set-cookie" not in response.headers
    assert len(http.cookies) == 0
    assert me.status_code == 401


async def test_unknown_user_and_wrong_password_look_the_same(client: Client) -> None:
    async with client() as http:
        wrong = await http.post("/auth/login", json={"username": "applicant", "password": "x"})
        unknown = await http.post("/auth/login", json={"username": "ghost", "password": "x"})

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


@pytest.mark.parametrize("body", [{}, {"username": "applicant"}, {"password": "x"}, "nope"])
async def test_a_malformed_login_body_is_422_and_sets_no_cookie(client: Client, body: Any) -> None:
    async with client() as http:
        response = await http.post("/auth/login", json=body)

    assert response.status_code == 422
    assert "set-cookie" not in response.headers


async def test_the_session_cookie_is_http_only_same_site_and_not_secure_by_default(
    client: Client,
) -> None:
    async with client() as http:
        response = await login(http)

    cookie = response.headers["set-cookie"].lower()
    assert cookie.startswith(f"{SESSION_COOKIE}=")
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert "path=/" in cookie
    assert "secure" not in cookie.replace("samesite", "")
    assert PASSWORDS["applicant"] not in cookie


async def test_the_cookie_is_flagged_secure_when_configured(client: Client) -> None:
    async with client(auth=make_auth_config(cookie_secure=True)) as http:
        response = await http.post(
            "/auth/login", json={"username": "applicant", "password": APPLICANT_PASSWORD}
        )

    assert "secure" in response.headers["set-cookie"].lower().replace("samesite", "")


async def test_the_cookie_lives_as_long_as_the_configured_session(client: Client) -> None:
    async with client(auth=make_auth_config(session_ttl_seconds=900)) as http:
        response = await login(http)

    assert "max-age=900" in response.headers["set-cookie"].lower()


async def test_logout_ends_the_session(client: Client) -> None:
    async with client(user="applicant") as http:
        response = await http.post("/auth/logout")
        after = await http.get("/me")

    assert response.status_code == 200
    assert after.status_code == 401
    assert len(http.cookies) == 0


async def test_me_never_returns_a_password_or_hash(client: Client) -> None:
    async with client(user="underwriter") as http:
        text = (await http.get("/me")).text

    assert "password" not in text.lower() and "hash" not in text.lower()


async def test_passwords_and_the_secret_never_appear_in_responses_or_logs(
    client: Client, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    bodies: list[httpx.Response] = []
    async with client() as http:
        for username, password in [*BAD_LOGINS, *PASSWORDS.items()]:
            bodies.append(
                await http.post("/auth/login", json={"username": username, "password": password})
            )
        bodies.append(await http.get("/me"))
        bodies.append(await http.post("/auth/logout"))

    everything = caplog.text + "".join(r.text for r in bodies)
    for secret in (
        APPLICANT_PASSWORD,
        UNDERWRITER_PASSWORD,
        SESSION_SECRET,
        "wrong-password",
    ):
        assert secret not in everything


@pytest.mark.parametrize("password", [APPLICANT_PASSWORD, "wrong-password"])
async def test_the_password_check_does_not_run_on_the_event_loop(
    client: Client, monkeypatch: pytest.MonkeyPatch, password: str
) -> None:
    """scrypt takes tens of milliseconds of CPU: on the loop it would stall every request."""
    seen: list[int] = []
    original = Users.authenticate

    def spy(self: Users, username: str, pw: str) -> User | None:
        seen.append(threading.get_ident())
        return original(self, username, pw)

    monkeypatch.setattr(Users, "authenticate", spy)
    async with client() as http:
        await http.post("/auth/login", json={"username": "applicant", "password": password})

    assert seen and seen[0] != threading.get_ident()


async def test_a_copied_cookie_stops_working_once_its_owner_logs_out(client: Client) -> None:
    async with client(user="underwriter") as http:
        copied = http.cookies[SESSION_COOKIE]
        await http.post("/auth/logout")  # the browser's cookie is cleared; the copy is not
        replay = await http.get("/me", headers={"Cookie": f"{SESSION_COOKIE}={copied}"})

    assert replay.status_code == 401


async def test_logging_out_one_session_leaves_the_same_users_other_session_alone(
    client: Client,
) -> None:
    async with client(user="applicant") as first, client(user="applicant") as second:
        await first.post("/auth/logout")
        still = await second.get("/me")

    assert still.status_code == 200
