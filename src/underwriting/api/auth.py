"""Demo-grade authentication: two seeded users and a signed, expiring session cookie.

Deliberately small and NOT production auth: no registration, password reset, lockout or
enforced HTTPS. Passwords come from settings, are hashed in memory at start-up and compared in
constant time; the session is a stateless HMAC-signed token (so logout only clears the cookie).
"""

import base64
import binascii
import hashlib
import hmac
import json
import math
import os
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from pydantic import SecretStr

from underwriting.config import Settings

SESSION_COOKIE = "uw_session"
MIN_SECRET_CHARS = 32
MAX_TOKEN_CHARS = 1024

_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class AuthConfigError(RuntimeError):
    """The login settings are missing or unusable: the app must not start."""


class Role(StrEnum):
    APPLICANT = "applicant"
    UNDERWRITER = "underwriter"


@dataclass(frozen=True)
class User:
    username: str
    role: Role


@dataclass(frozen=True)
class AuthConfig:
    session_secret: SecretStr
    applicant_password: SecretStr
    underwriter_password: SecretStr
    session_ttl_seconds: int = 8 * 3600
    cookie_secure: bool = False

    @classmethod
    def from_settings(cls, settings: Settings) -> "AuthConfig":
        secret = settings.session_secret
        if secret is None or len(secret.get_secret_value()) < MIN_SECRET_CHARS:
            raise AuthConfigError(
                f"UW_SESSION_SECRET must be set to at least {MIN_SECRET_CHARS} characters"
            )
        applicant = _password("UW_APPLICANT_PASSWORD", settings.applicant_password)
        underwriter = _password("UW_UNDERWRITER_PASSWORD", settings.underwriter_password)
        return cls(
            session_secret=secret,
            applicant_password=applicant,
            underwriter_password=underwriter,
            session_ttl_seconds=settings.session_ttl_seconds,
            cookie_secure=settings.cookie_secure,
        )


def _password(name: str, value: SecretStr | None) -> SecretStr:
    if value is None or not value.get_secret_value().strip():
        raise AuthConfigError(f"{name} must be set")
    return value


# -- passwords ---------------------------------------------------------------------------------


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, hashed: str) -> bool:
    try:
        scheme, salt_hex, digest_hex = hashed.split("$")
        if scheme != "scrypt":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt_hex), **_SCRYPT)
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)


# -- sessions ----------------------------------------------------------------------------------


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class SessionSigner:
    """`{user, id, expiry}` signed with HMAC-SHA256; anything else reads as no session.

    Tokens are stateless, so logout revokes by token id in memory: a copied cookie stops working,
    other sessions of the same user do not. The list forgets a token once it would have expired
    anyway and is empty after a restart (a restart revives a revoked cookie until it expires).
    """

    def __init__(
        self,
        secret: SecretStr,
        *,
        ttl_seconds: int,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._key = secret.get_secret_value().encode()
        self._ttl = ttl_seconds
        self._clock = clock
        self._revoked: dict[str, float] = {}  # token id -> its expiry

    @property
    def revoked_count(self) -> int:
        return len(self._revoked)

    def _sign(self, body: str) -> str:
        return _b64(hmac.new(self._key, body.encode(), hashlib.sha256).digest())

    def issue(self, username: str) -> str:
        payload = {
            "u": username,
            "jti": secrets.token_urlsafe(12),
            "exp": self._clock() + self._ttl,
        }
        body = _b64(json.dumps(payload, separators=(",", ":")).encode())
        return f"{body}.{self._sign(body)}"

    def _parse(self, token: str) -> tuple[str, str, float] | None:
        """(username, token id, expiry) of a genuinely signed, well-formed token."""
        if len(token) > MAX_TOKEN_CHARS:
            return None
        body, dot, signature = token.partition(".")
        if not dot or not hmac.compare_digest(self._sign(body).encode(), signature.encode()):
            return None
        try:
            payload = json.loads(_unb64(body))
            username, token_id, raw_expiry = payload["u"], payload["jti"], payload["exp"]
            expires = float(raw_expiry)
        except (ValueError, KeyError, TypeError, binascii.Error):
            return None
        if (
            not isinstance(username, str)
            or not isinstance(token_id, str)
            or isinstance(raw_expiry, bool)
            or not math.isfinite(expires)
        ):
            return None
        return username, token_id, expires

    def read(self, token: str) -> str | None:
        now = self._clock()
        self._revoked = {i: exp for i, exp in self._revoked.items() if exp > now}
        parsed = self._parse(token)
        if parsed is None:
            return None
        username, token_id, expires = parsed
        if now >= expires or token_id in self._revoked:
            return None
        return username

    def revoke(self, token: str) -> None:
        parsed = self._parse(token)
        if parsed is not None:
            self._revoked[parsed[1]] = parsed[2]


# -- users -------------------------------------------------------------------------------------


class Users:
    """The two seeded users. Passwords are hashed once, in memory."""

    def __init__(self, config: AuthConfig) -> None:
        self._users = {
            "applicant": (
                User("applicant", Role.APPLICANT),
                hash_password(config.applicant_password.get_secret_value()),
            ),
            "underwriter": (
                User("underwriter", Role.UNDERWRITER),
                hash_password(config.underwriter_password.get_secret_value()),
            ),
        }
        self._decoy = hash_password(os.urandom(16).hex())

    def get(self, username: str) -> User | None:
        entry = self._users.get(username)
        return None if entry is None else entry[0]

    def authenticate(self, username: str, password: str) -> User | None:
        entry = self._users.get(username)
        # An unknown user still pays for a hash check, so timing does not reveal who exists.
        matches = verify_password(password, entry[1] if entry else self._decoy)
        return entry[0] if entry and matches else None
