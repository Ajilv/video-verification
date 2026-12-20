"""Optional API-key gate for the HTTP endpoints."""

import hmac

from fastapi import Depends, Header, HTTPException, status

from app.config import Settings, get_settings


def _matches(presented: str, expected: str) -> bool:
    """Compare two keys in constant time.

    Args:
        presented: The credential supplied by the caller.
        expected: The configured key.

    Returns:
        True when they match.
    """
    return hmac.compare_digest(
        presented.encode("utf-8", "surrogateescape"),
        expected.encode("utf-8", "surrogateescape"),
    )


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    """Reject the request with 401 unless it carries the configured ``X-API-Key``.

    With no ``API_KEY`` configured every caller is let through, which is only
    allowed in development (see ``Settings``).

    Args:
        x_api_key: The ``X-API-Key`` header.
        settings: Application settings.

    Raises:
        HTTPException: 401 when a key is configured and the header does not match.
    """
    expected = settings.API_KEY
    if not expected:
        return
    if not _matches(x_api_key or "", expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
        )
