from __future__ import annotations

import json
import logging
import time
from io import BytesIO
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from fastapi.testclient import TestClient
from jwt import PyJWKClient

from api import auth
from api.auth import (
    AuthenticatedPrincipal,
    IdentityProviderUnavailableError,
    InvalidAccessTokenError,
    OIDCSettings,
    validate_access_token,
)
from api.main import app


@pytest.fixture(scope="module")
def rsa_keys() -> tuple[bytes, RSAPublicKey]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    return private_bytes, private_key.public_key()


@pytest.fixture
def oidc_settings() -> OIDCSettings:
    return OIDCSettings()


class StaticJwkClient(PyJWKClient):
    def __init__(self, jwk_set: dict[str, Any]) -> None:
        super().__init__(
            "http://localhost:8081/realms/helios/protocol/openid-connect/certs",
            cache_keys=True,
            timeout=1,
        )
        self._jwk_set = jwk_set

    def fetch_data(self) -> dict[str, Any]:
        return self._jwk_set


def _client_with_public_key(
    public_key: RSAPublicKey,
    kid: str = "unit-test-key",
) -> PyJWKClient:
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(public_key))
    jwk.update({"kid": kid, "use": "sig", "alg": "RS256"})
    return StaticJwkClient({"keys": [jwk]})


def _make_token(
    private_key: bytes,
    claims: dict[str, Any] | None = None,
    algorithm: str = "RS256",
) -> str:
    token_claims: dict[str, Any] = {
        "iss": auth.DEFAULT_ISSUER,
        "sub": "local-test-user",
        "aud": auth.DEFAULT_AUDIENCE,
        "iat": int(time.time()),
        "exp": int(time.time()) + 300,
    }
    if claims is not None:
        token_claims.update(claims)
    return jwt.encode(
        token_claims,
        private_key if algorithm == "RS256" else "not-a-real-key-at-least-32-bytes",
        algorithm=algorithm,
        headers={"kid": "unit-test-key"},
    )


def test_access_token_requires_valid_rs256_signature_and_expected_claims(
    rsa_keys: tuple[bytes, RSAPublicKey],
    oidc_settings: OIDCSettings,
) -> None:
    private_key, public_key = rsa_keys
    token = _make_token(private_key)

    principal = validate_access_token(
        token,
        settings=oidc_settings,
        jwks_client=_client_with_public_key(public_key),
    )

    assert principal.subject == "local-test-user"
    assert principal.issuer == oidc_settings.issuer
    assert principal.audiences == (oidc_settings.audience,)
    assert principal.user_id == validate_access_token(
        token,
        settings=oidc_settings,
        jwks_client=_client_with_public_key(public_key),
    ).user_id


def test_access_token_accepts_expected_audience_in_audience_list(
    rsa_keys: tuple[bytes, RSAPublicKey],
    oidc_settings: OIDCSettings,
) -> None:
    private_key, public_key = rsa_keys
    token = _make_token(
        private_key,
        {"aud": ["account", oidc_settings.audience]},
    )

    principal = validate_access_token(
        token,
        settings=oidc_settings,
        jwks_client=_client_with_public_key(public_key),
    )

    assert principal.audiences == ("account", oidc_settings.audience)


@pytest.mark.parametrize(
    "claims",
    [
        {"aud": "another-api"},
        {"iss": "https://attacker.invalid/realm"},
        {"aud": None},
        {"exp": None},
        {"iat": None},
        {"sub": None},
    ],
)
def test_access_token_rejects_wrong_or_missing_audience_and_issuer(
    rsa_keys: tuple[bytes, RSAPublicKey],
    oidc_settings: OIDCSettings,
    claims: dict[str, Any],
) -> None:
    private_key, public_key = rsa_keys
    token = _make_token(private_key, claims)

    with pytest.raises(InvalidAccessTokenError):
        validate_access_token(
            token,
            settings=oidc_settings,
            jwks_client=_client_with_public_key(public_key),
        )


def test_access_token_rejects_non_rs256_algorithm(
    rsa_keys: tuple[bytes, RSAPublicKey],
    oidc_settings: OIDCSettings,
) -> None:
    private_key, public_key = rsa_keys
    token = _make_token(private_key, algorithm="HS256")

    with pytest.raises(InvalidAccessTokenError, match="algorithm"):
        validate_access_token(
            token,
            settings=oidc_settings,
            jwks_client=_client_with_public_key(public_key),
        )


def test_access_token_rejects_invalid_signature(
    rsa_keys: tuple[bytes, RSAPublicKey],
    oidc_settings: OIDCSettings,
) -> None:
    private_key = rsa_keys[0]
    token = _make_token(private_key)
    wrong_private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    with pytest.raises(InvalidAccessTokenError):
        validate_access_token(
            token,
            settings=oidc_settings,
            jwks_client=_client_with_public_key(wrong_private_key.public_key()),
        )


def test_oidc_discovery_must_match_configured_issuer_and_jwks(
    monkeypatch: pytest.MonkeyPatch,
    oidc_settings: OIDCSettings,
) -> None:
    metadata = {
        "issuer": oidc_settings.issuer,
        "jwks_uri": oidc_settings.jwks_url,
    }

    def fake_urlopen(url: str, timeout: int) -> BytesIO:
        assert url == oidc_settings.discovery_url
        assert timeout == auth.OIDC_REQUEST_TIMEOUT_SECONDS
        return BytesIO(json.dumps(metadata).encode("utf-8"))

    monkeypatch.setattr(
        auth,
        "urlopen",
        fake_urlopen,
    )
    auth._load_jwks_client.cache_clear()
    try:
        client = auth.get_jwks_client(oidc_settings)
    finally:
        auth._load_jwks_client.cache_clear()

    assert isinstance(client, PyJWKClient)


def test_oidc_discovery_mismatch_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    oidc_settings: OIDCSettings,
) -> None:
    metadata = {
        "issuer": "https://attacker.invalid/realm",
        "jwks_uri": oidc_settings.jwks_url,
    }

    def fake_urlopen(url: str, timeout: int) -> BytesIO:
        assert url == oidc_settings.discovery_url
        assert timeout == auth.OIDC_REQUEST_TIMEOUT_SECONDS
        return BytesIO(json.dumps(metadata).encode("utf-8"))

    monkeypatch.setattr(
        auth,
        "urlopen",
        fake_urlopen,
    )
    auth._load_jwks_client.cache_clear()
    try:
        with pytest.raises(IdentityProviderUnavailableError, match="issuer"):
            auth.get_jwks_client(oidc_settings)
    finally:
        auth._load_jwks_client.cache_clear()


def test_oidc_discovery_must_match_configured_jwks(
    monkeypatch: pytest.MonkeyPatch,
    oidc_settings: OIDCSettings,
) -> None:
    metadata = {
        "issuer": oidc_settings.issuer,
        "jwks_uri": "https://attacker.invalid/keys",
    }

    def fake_urlopen(url: str, timeout: int) -> BytesIO:
        assert url == oidc_settings.discovery_url
        assert timeout == auth.OIDC_REQUEST_TIMEOUT_SECONDS
        return BytesIO(json.dumps(metadata).encode("utf-8"))

    monkeypatch.setattr(auth, "urlopen", fake_urlopen)
    auth._load_jwks_client.cache_clear()
    try:
        with pytest.raises(IdentityProviderUnavailableError, match="JWKS URI"):
            auth.get_jwks_client(oidc_settings)
    finally:
        auth._load_jwks_client.cache_clear()


def test_nonlocal_identity_provider_requires_https() -> None:
    with pytest.raises(IdentityProviderUnavailableError, match="HTTPS"):
        auth._validate_provider_url(
            "http://keycloak.example/realms/helios",
            "HELIOS_OIDC_ISSUER",
        )


def test_auth_me_rejects_requests_without_bearer_token() -> None:
    with TestClient(app) as client:
        response = client.get("/auth/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_auth_me_returns_verified_server_side_identity(
    monkeypatch: pytest.MonkeyPatch,
    rsa_keys: tuple[bytes, RSAPublicKey],
    oidc_settings: OIDCSettings,
) -> None:
    private_key, public_key = rsa_keys
    token = _make_token(private_key)
    expected_user_id = auth._user_id_for_claims(
        oidc_settings.issuer,
        "local-test-user",
    )

    def fake_jwks_client(settings: OIDCSettings) -> PyJWKClient:
        assert settings == oidc_settings
        return _client_with_public_key(public_key)

    monkeypatch.setenv("HELIOS_OIDC_ISSUER", oidc_settings.issuer)
    monkeypatch.setenv("HELIOS_JWT_AUDIENCE", oidc_settings.audience)
    monkeypatch.setattr(
        auth,
        "get_jwks_client",
        fake_jwks_client,
    )

    with TestClient(app) as client:
        response = client.get(
            "/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "user_id": str(expected_user_id),
        "subject": "local-test-user",
        "issuer": oidc_settings.issuer,
    }


def test_invalid_bearer_token_returns_generic_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def invalid_token(token: str) -> AuthenticatedPrincipal:
        assert token
        raise InvalidAccessTokenError("private detail")

    monkeypatch.setattr(
        auth,
        "validate_access_token",
        invalid_token,
    )

    with TestClient(app) as client:
        response = client.get(
            "/auth/me",
            headers={"Authorization": "Bearer test-token-secret"},
        )

    assert response.status_code == 401
    assert "test-token-secret" not in response.text
    assert "private detail" not in response.text


def test_malformed_bearer_logs_only_safe_failure_category(
    caplog: pytest.LogCaptureFixture,
) -> None:
    token = "malformed-test-token"
    with caplog.at_level(logging.INFO, logger="api.auth"):
        with TestClient(app) as client:
            response = client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {token}"},
            )

    assert response.status_code == 401
    assert "DecodeError" in caplog.text
    assert token not in caplog.text


def test_unavailable_identity_provider_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(token: str) -> AuthenticatedPrincipal:
        assert token
        raise IdentityProviderUnavailableError("private provider detail")

    monkeypatch.setattr(auth, "validate_access_token", unavailable)

    with TestClient(app) as client:
        response = client.get(
            "/auth/me",
            headers={"Authorization": "Bearer test-token"},
        )

    assert response.status_code == 503
    assert "private provider detail" not in response.text
