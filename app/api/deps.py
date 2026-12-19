"""Shared API dependencies: authentication."""

import hmac
from typing import Annotated

from fastapi import Cookie, Depends, Header, HTTPException, status
from pydantic import SecretStr

from app.settings import Settings, get_settings

SettingsDep = Annotated[Settings, Depends(get_settings)]


def _matches(candidate: str | None, keys: list[SecretStr]) -> bool:
    if not candidate:
        return False
    # Compare against every key so timing does not reveal which one matched.
    found = False
    for key in keys:
        found |= hmac.compare_digest(candidate.encode(), key.get_secret_value().encode())
    return found


def require_admin(
    settings: SettingsDep,
    x_admin_key: Annotated[str | None, Header()] = None,
) -> None:
    if settings.admin_api_key is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Admin API is not configured")
    if not _matches(x_admin_key, [settings.admin_api_key]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid admin key")


def require_api_key(
    settings: SettingsDep,
    x_api_key: Annotated[str | None, Header()] = None,
) -> str:
    """Returns a short, non-secret label for the caller (used for rate limits and audit)."""
    if not settings.service_api_keys:
        if settings.environment == "prod":
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API keys are not configured")
        return "anonymous-dev"
    if not _matches(x_api_key, settings.service_api_keys):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Missing or invalid API key",
            headers={"WWW-Authenticate": "X-API-Key"},
        )
    assert x_api_key is not None
    return "key-" + hmac.new(b"busyai", x_api_key.encode(), "sha256").hexdigest()[:8]


REVIEWER_COOKIE = "busyai_reviewer"


def reviewer_for(settings: Settings, key: str | None) -> str | None:
    """The reviewer name for a key, compared in constant time against every configured key."""
    if not key:
        return None
    found: str | None = None
    for candidate, name in settings.reviewers.items():
        if hmac.compare_digest(key.encode(), candidate.encode()):
            found = name
    return found


def require_reviewer(
    settings: SettingsDep,
    x_reviewer_key: Annotated[str | None, Header()] = None,
    busyai_reviewer: Annotated[str | None, Cookie()] = None,
) -> str:
    """Returns the reviewer's name, which is what the audit log records."""
    if not settings.reviewers:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No reviewers are configured")
    name = reviewer_for(settings, x_reviewer_key or busyai_reviewer)
    if name is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid reviewer key")
    return name
