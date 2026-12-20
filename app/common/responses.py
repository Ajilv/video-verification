"""The response envelope every endpoint returns."""

from typing import Any

from pydantic import BaseModel


class ApiResponse(BaseModel):
    """``{"status": bool, "message": str, "data": ...}``."""

    status: bool
    message: str
    data: Any | None = None


def success_response(message: str, data: Any = None) -> dict:
    """Build a successful response envelope.

    Args:
        message: Human-readable summary of what succeeded.
        data: Optional payload.

    Returns:
        The envelope as a plain dict, ready to serialise.
    """
    return ApiResponse(status=True, message=message, data=data).model_dump()


def error_response(message: str, data: Any = None) -> dict:
    """Build a failed response envelope.

    Args:
        message: Human-readable description of what went wrong.
        data: Optional payload, such as validation detail.

    Returns:
        The envelope as a plain dict, ready to serialise.
    """
    return ApiResponse(status=False, message=message, data=data).model_dump()
