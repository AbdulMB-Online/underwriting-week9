"""Shared by the API tests (unit and integration): demo credentials, an AuthConfig, a login helper.

These are throwaway test values; the real ones come from UW_* environment settings.
"""

from typing import Any

import httpx
from pydantic import SecretStr

from underwriting.api.auth import AuthConfig

APPLICANT_PASSWORD = "applicant-test-password"
UNDERWRITER_PASSWORD = "underwriter-test-password"
SESSION_SECRET = "test-session-secret-0123456789-abcdefghij"
PASSWORDS = {"applicant": APPLICANT_PASSWORD, "underwriter": UNDERWRITER_PASSWORD}


def make_auth_config(**overrides: Any) -> AuthConfig:
    values: dict[str, Any] = {
        "session_secret": SecretStr(SESSION_SECRET),
        "applicant_password": SecretStr(APPLICANT_PASSWORD),
        "underwriter_password": SecretStr(UNDERWRITER_PASSWORD),
    }
    values.update(overrides)
    return AuthConfig(**values)


async def login(http: httpx.AsyncClient, username: str = "applicant") -> httpx.Response:
    """Log the client in (replacing any earlier session cookie) and return the response."""
    response = await http.post(
        "/auth/login", json={"username": username, "password": PASSWORDS[username]}
    )
    assert response.status_code == 200, response.text
    return response
