"""Keycloak OIDC JWT validation and authenticated HELIOS user identity."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import urlopen
from uuid import NAMESPACE_URL, UUID, uuid5

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient
from jwt.exceptions import (
    InvalidKeyError,
    InvalidTokenError,
    PyJWKClientConnectionError,
    PyJWKClientError,
    PyJWKError,
    PyJWKSetError,
)


logger = logging.getLogger(__name__)

DEFAULT_ISSUER = "http://localhost:8081/realms/helios"
DEFAULT_AUDIENCE = "helios-api"
DEFAULT_DISCOVERY_URL = (
    "http://localhost:8081/realms/helios/.well-known/openid-configuration"
)
DEFAULT_JWKS_URL = (
    "http://localhost:8081/realms/helios/protocol/openid-connect/certs"
)
JWT_ALGORITHM = "RS256"
JWT_LEEWAY_SECONDS = 30
OIDC_REQUEST_TIMEOUT_SECONDS = 3
_LOCAL_HTTP_HOSTS = {"localhost", "127.0.0.1", "::1"}
_bearer_scheme = HTTPBearer(auto_error=False)


class InvalidAccessTokenError(ValueError):
    """The provided token is invalid for this API."""


class IdentityProviderUnavailableError(RuntimeError):
    """OIDC metadata or signing keys could not be retrieved or trusted."""


@dataclass(frozen=True)
class OIDCSettings:
    issuer: str = DEFAULT_ISSUER
    audience: str = DEFAULT_AUDIENCE
    discovery_url: str = DEFAULT_DISCOVERY_URL
    jwks_url: str = DEFAULT_JWKS_URL

    @classmethod
    def from_environment(cls) -> OIDCSettings:
        return cls(
            issuer=os.environ.get("HELIOS_OIDC_ISSUER", DEFAULT_ISSUER),
            audience=os.environ.get("HELIOS_JWT_AUDIENCE", DEFAULT_AUDIENCE),
            discovery_url=os.environ.get(
                "HELIOS_OIDC_DISCOVERY_URL",
                DEFAULT_DISCOVERY_URL,
            ),
            jwks_url=os.environ.get("HELIOS_OIDC_JWKS_URL", DEFAULT_JWKS_URL),
        )


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    user_id: UUID
    subject: str
    issuer: str
    audiences: tuple[str, ...]


def _validate_provider_url(url: str, setting_name: str) -> None:
    try:
        parsed = urlparse(url)
        hostname = parsed.hostname
    except ValueError as exc:
        raise IdentityProviderUnavailableError(
            f"{setting_name} must be a valid absolute HTTP(S) URL."
        ) from exc
    if parsed.scheme not in {"http", "https"} or not hostname:
        raise IdentityProviderUnavailableError(
            f"{setting_name} must be an absolute HTTP(S) URL."
        )
    if parsed.username or parsed.password or parsed.fragment:
        raise IdentityProviderUnavailableError(
            f"{setting_name} must not include credentials or a fragment."
        )
    if parsed.scheme == "http" and hostname.lower() not in _LOCAL_HTTP_HOSTS:
        raise IdentityProviderUnavailableError(
            f"{setting_name} must use HTTPS outside localhost."
        )


@lru_cache(maxsize=8)
def _load_jwks_client(settings: OIDCSettings) -> PyJWKClient:
    _validate_provider_url(settings.issuer, "HELIOS_OIDC_ISSUER")
    _validate_provider_url(settings.discovery_url, "HELIOS_OIDC_DISCOVERY_URL")
    _validate_provider_url(settings.jwks_url, "HELIOS_OIDC_JWKS_URL")
    if not settings.audience.strip():
        raise IdentityProviderUnavailableError("HELIOS_JWT_AUDIENCE is required.")

    try:
        with urlopen(
            settings.discovery_url,
            timeout=OIDC_REQUEST_TIMEOUT_SECONDS,
        ) as response:
            metadata: Any = json.load(response)
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise IdentityProviderUnavailableError(
            "Could not load Keycloak OIDC discovery metadata."
        ) from exc

    if not isinstance(metadata, dict):
        raise IdentityProviderUnavailableError(
            "Keycloak OIDC discovery metadata must be a JSON object."
        )
    if metadata.get("issuer") != settings.issuer:
        raise IdentityProviderUnavailableError(
            "OIDC discovery issuer does not match HELIOS_OIDC_ISSUER."
        )
    if metadata.get("jwks_uri") != settings.jwks_url:
        raise IdentityProviderUnavailableError(
            "OIDC discovery JWKS URI does not match HELIOS_OIDC_JWKS_URL."
        )

    return PyJWKClient(
        settings.jwks_url,
        cache_keys=True,
        timeout=OIDC_REQUEST_TIMEOUT_SECONDS,
    )


def get_jwks_client(settings: OIDCSettings) -> PyJWKClient:
    return _load_jwks_client(settings)


def _user_id_for_claims(issuer: str, subject: str) -> UUID:
    return uuid5(NAMESPACE_URL, f"helios-ai-user:{issuer}:{subject}")


def validate_access_token(
    token: str,
    settings: OIDCSettings | None = None,
    jwks_client: PyJWKClient | None = None,
) -> AuthenticatedPrincipal:
    resolved_settings = settings or OIDCSettings.from_environment()
    try:
        header = jwt.get_unverified_header(token)
    except InvalidTokenError as exc:
        raise InvalidAccessTokenError("Malformed JWT.") from exc

    if header.get("alg") != JWT_ALGORITHM:
        raise InvalidAccessTokenError("JWT algorithm is not allowed.")
    if not isinstance(header.get("kid"), str) or not header["kid"]:
        raise InvalidAccessTokenError("JWT is missing a signing key identifier.")

    try:
        client = jwks_client or get_jwks_client(resolved_settings)
        signing_key = client.get_signing_key_from_jwt(token).key
    except PyJWKClientConnectionError as exc:
        raise IdentityProviderUnavailableError(
            "Could not retrieve Keycloak signing keys."
        ) from exc
    except (InvalidKeyError, PyJWKError, PyJWKSetError) as exc:
        raise IdentityProviderUnavailableError(
            "Keycloak returned an invalid signing key set."
        ) from exc
    except PyJWKClientError as exc:
        raise InvalidAccessTokenError("JWT signing key was not recognized.") from exc

    try:
        claims = jwt.decode(
            token,
            signing_key,
            algorithms=[JWT_ALGORITHM],
            audience=resolved_settings.audience,
            issuer=resolved_settings.issuer,
            leeway=JWT_LEEWAY_SECONDS,
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
        )
    except InvalidKeyError as exc:
        raise IdentityProviderUnavailableError(
            "Keycloak signing key could not be used."
        ) from exc
    except InvalidTokenError as exc:
        raise InvalidAccessTokenError("JWT claims or signature are invalid.") from exc

    subject = claims.get("sub")
    issuer = claims.get("iss")
    audience_claim = claims.get("aud")
    if not isinstance(subject, str) or not subject.strip():
        raise InvalidAccessTokenError("JWT subject must be a non-empty string.")
    if not isinstance(issuer, str) or not issuer:
        raise InvalidAccessTokenError("JWT issuer must be a non-empty string.")
    if isinstance(audience_claim, str):
        audiences = (audience_claim,)
    elif (
        isinstance(audience_claim, list)
        and audience_claim
        and all(isinstance(audience, str) and audience for audience in audience_claim)
    ):
        audiences = tuple(audience_claim)
    else:
        raise InvalidAccessTokenError("JWT audience claim is invalid.")

    return AuthenticatedPrincipal(
        user_id=_user_id_for_claims(issuer, subject),
        subject=subject,
        issuer=issuer,
        audiences=audiences,
    )


def require_authenticated_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedPrincipal:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="A valid bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        return validate_access_token(credentials.credentials)
    except InvalidAccessTokenError as exc:
        failure_type = type(exc.__cause__ or exc).__name__
        logger.info("Rejected an invalid bearer token (%s).", failure_type)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except IdentityProviderUnavailableError as exc:
        logger.error("Keycloak token validation is unavailable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Identity provider is unavailable.",
        ) from exc
