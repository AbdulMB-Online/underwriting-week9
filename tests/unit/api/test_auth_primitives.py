"""Demo-grade auth building blocks: password hashes, signed expiring sessions, the two users."""

import base64
import json

import pytest
from pydantic import SecretStr

from tests.api_helpers import (
    APPLICANT_PASSWORD,
    SESSION_SECRET,
    UNDERWRITER_PASSWORD,
    make_auth_config,
)
from underwriting.api import auth
from underwriting.api.auth import (
    AuthConfig,
    AuthConfigError,
    Role,
    SessionSigner,
    Users,
    hash_password,
    verify_password,
)
from underwriting.config import Settings

# -- password hashes ---------------------------------------------------------------------------


def test_a_hash_is_not_the_password_and_checks_the_right_one_only() -> None:
    hashed = hash_password("s3cret-pass")

    assert "s3cret-pass" not in hashed
    assert verify_password("s3cret-pass", hashed) is True
    assert verify_password("s3cret-pasS", hashed) is False
    assert verify_password("", hashed) is False


def test_hashes_are_salted() -> None:
    assert hash_password("same") != hash_password("same")


@pytest.mark.parametrize("garbage", ["", "plaintext", "scrypt$", "a$b$c$d$e", "\x00"])
def test_a_malformed_stored_hash_is_a_mismatch_not_a_crash(garbage: str) -> None:
    assert verify_password("anything", garbage) is False


# -- signed sessions ---------------------------------------------------------------------------


def _signer(now: float = 1_000.0, ttl: int = 60, secret: str = SESSION_SECRET) -> SessionSigner:
    return SessionSigner(SecretStr(secret), ttl_seconds=ttl, clock=lambda: now)


def test_a_session_token_round_trips_to_the_username() -> None:
    signer = _signer()

    assert signer.read(signer.issue("applicant")) == "applicant"


def test_a_token_expires_after_its_ttl() -> None:
    token = _signer(now=1_000.0, ttl=60).issue("applicant")

    assert _signer(now=1_059.0, ttl=60).read(token) == "applicant"
    assert _signer(now=1_061.0, ttl=60).read(token) is None


def test_a_token_signed_with_another_secret_is_rejected() -> None:
    forged = _signer(secret="another-secret-0123456789-abcdefghijklmn").issue("underwriter")

    assert _signer().read(forged) is None


def test_a_tampered_token_is_rejected() -> None:
    signer = _signer()
    token = signer.issue("applicant")
    body, _, signature = token.rpartition(".")
    flipped = signature[:-1] + ("A" if signature[-1] != "A" else "B")

    assert signer.read(f"{body}.{flipped}") is None
    assert signer.read(f"{body}x.{signature}") is None
    assert signer.read(body) is None


@pytest.mark.parametrize("garbage", ["", ".", "..", "abc", "a.b", "\x00.\x00", "é.é"])
def test_garbage_tokens_are_rejected_not_raised(garbage: str) -> None:
    assert _signer().read(garbage) is None


# -- the two users -----------------------------------------------------------------------------


def test_each_demo_user_signs_in_with_their_own_password_and_role() -> None:
    users = Users(make_auth_config())

    applicant = users.authenticate("applicant", APPLICANT_PASSWORD)
    underwriter = users.authenticate("underwriter", UNDERWRITER_PASSWORD)

    assert applicant is not None and applicant.role is Role.APPLICANT
    assert underwriter is not None and underwriter.role is Role.UNDERWRITER
    assert users.get("applicant") == applicant


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("applicant", UNDERWRITER_PASSWORD),
        ("underwriter", APPLICANT_PASSWORD),
        ("applicant", ""),
        ("nobody", APPLICANT_PASSWORD),
        ("", ""),
    ],
)
def test_wrong_credentials_authenticate_nobody(username: str, password: str) -> None:
    assert Users(make_auth_config()).authenticate(username, password) is None


def test_an_unknown_user_still_costs_a_password_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """So response time does not reveal which usernames exist."""
    checked: list[str] = []

    def spy(password: str, hashed: str) -> bool:
        checked.append(password)
        return False

    monkeypatch.setattr(auth, "verify_password", spy)

    assert Users(make_auth_config()).authenticate("nobody", "guess") is None
    assert checked == ["guess"]


def test_only_the_two_seeded_users_exist() -> None:
    users = Users(make_auth_config())

    assert users.get("applicant") is not None
    assert users.get("underwriter") is not None
    assert users.get("admin") is None


# -- config ------------------------------------------------------------------------------------


def test_the_config_never_shows_its_secrets() -> None:
    config = make_auth_config()
    text = repr(config) + str(config)

    for secret in (SESSION_SECRET, APPLICANT_PASSWORD, UNDERWRITER_PASSWORD):
        assert secret not in text


def test_config_defaults_are_a_session_of_hours_and_a_non_secure_cookie() -> None:
    config = make_auth_config()

    assert 0 < config.session_ttl_seconds <= 24 * 3600
    assert config.cookie_secure is False


def _settings(**env: str) -> Settings:
    return Settings(_env_file=None, **env)  # type: ignore[arg-type]


def test_config_is_built_from_settings() -> None:
    settings = _settings(
        session_secret=SESSION_SECRET,
        applicant_password=APPLICANT_PASSWORD,
        underwriter_password=UNDERWRITER_PASSWORD,
        session_ttl_seconds="120",
        cookie_secure="true",
    )

    config = AuthConfig.from_settings(settings)

    assert config.session_secret.get_secret_value() == SESSION_SECRET
    assert config.session_ttl_seconds == 120
    assert config.cookie_secure is True


@pytest.mark.parametrize(
    "missing", ["session_secret", "applicant_password", "underwriter_password"]
)
def test_a_missing_secret_or_password_is_refused_by_name(missing: str) -> None:
    values = {
        "session_secret": SESSION_SECRET,
        "applicant_password": APPLICANT_PASSWORD,
        "underwriter_password": UNDERWRITER_PASSWORD,
    }
    del values[missing]

    with pytest.raises(AuthConfigError, match=f"UW_{missing.upper()}"):
        AuthConfig.from_settings(_settings(**values))


def test_a_short_session_secret_is_refused() -> None:
    settings = _settings(
        session_secret="too-short",
        applicant_password=APPLICANT_PASSWORD,
        underwriter_password=UNDERWRITER_PASSWORD,
    )

    with pytest.raises(AuthConfigError, match="UW_SESSION_SECRET"):
        AuthConfig.from_settings(settings)


def test_a_blank_password_is_refused() -> None:
    settings = _settings(
        session_secret=SESSION_SECRET,
        applicant_password="   ",
        underwriter_password=UNDERWRITER_PASSWORD,
    )

    with pytest.raises(AuthConfigError, match="UW_APPLICANT_PASSWORD"):
        AuthConfig.from_settings(settings)


# -- hardening (review findings) ---------------------------------------------------------------


def _signed(signer: SessionSigner, payload: dict[str, object]) -> str:
    """A token with the right signature but a payload `issue` would never produce."""
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    return f"{body}.{signer._sign(body)}"


@pytest.mark.parametrize("expiry", [float("nan"), float("inf"), float("-inf"), "soon", None, True])
def test_a_signed_token_with_a_non_finite_or_odd_expiry_is_rejected(expiry: object) -> None:
    signer = _signer()

    assert signer.read(_signed(signer, {"u": "applicant", "jti": "x", "exp": expiry})) is None


def test_an_oversized_token_is_rejected_unread() -> None:
    signer = _signer()

    assert signer.read(signer.issue("u" * 5_000)) is None
    assert signer.read("a" * 100_000) is None


def test_a_revoked_token_is_rejected_but_another_of_the_same_user_is_not() -> None:
    signer = _signer()
    first, second = signer.issue("applicant"), signer.issue("applicant")

    signer.revoke(first)

    assert signer.read(first) is None
    assert signer.read(second) == "applicant"


def test_revoking_garbage_or_twice_is_harmless() -> None:
    signer = _signer()
    token = signer.issue("applicant")

    signer.revoke("garbage")
    signer.revoke(token)
    signer.revoke(token)

    assert signer.read(token) is None


def test_the_revocation_list_forgets_a_token_once_it_has_expired() -> None:
    now = [1_000.0]
    signer = SessionSigner(SecretStr(SESSION_SECRET), ttl_seconds=60, clock=lambda: now[0])
    signer.revoke(signer.issue("applicant"))
    assert signer.revoked_count == 1

    now[0] += 61
    signer.read(signer.issue("applicant"))  # any read may tidy up

    assert signer.revoked_count == 0
