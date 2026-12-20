"""HTTP endpoints for video verification.

Meant to be called by your own backend, not directly by a browser: the backend
knows who the user is and passes that as ``subject_id``.
"""

import json
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import ValidationError

from app.common.auth import require_api_key
from app.common.exceptions import InvalidVerificationMediaError, VerificationUnavailableError
from app.common.logger import get_logger
from app.common.responses import success_response
from app.config import Settings, get_settings
from app.modules.verification.models import CreateSessionRequest, PromptEvent
from app.modules.verification.service import VerificationService
from app.modules.verification.store import InMemorySessionStore, RedisSessionStore, SessionStore

logger = get_logger(__name__)

router = APIRouter(
    prefix="/api/v1/verification", tags=["verification"], dependencies=[Depends(require_api_key)]
)

_verification_service: VerificationService | None = None


def build_session_store(settings: Settings) -> SessionStore:
    """Redis when ``VERIFICATION_REDIS_URL`` is set, otherwise in memory.

    Args:
        settings: Application settings.

    Returns:
        The session store.

    Raises:
        VerificationUnavailableError: If Redis is configured but the redis
            package is missing.
    """
    if not settings.VERIFICATION_REDIS_URL:
        return InMemorySessionStore()
    try:
        import redis
    except ImportError:
        raise VerificationUnavailableError(
            "VERIFICATION_REDIS_URL is set but the redis package is not installed."
        )
    return RedisSessionStore(redis.Redis.from_url(settings.VERIFICATION_REDIS_URL))


def get_verification_service(settings: Settings = Depends(get_settings)) -> VerificationService:
    """Return the process-wide VerificationService, built on first use.

    The speech-to-text provider comes from ``build_stt_provider`` (``STT_PROVIDER``).
    A switched-off feature answers 503 without building anything, and a
    provider that cannot be built leaves the digits unchecked (sent to review)
    rather than failing every request.
    """
    global _verification_service
    if not settings.VIDEO_VERIFICATION_ENABLED:
        raise VerificationUnavailableError(
            "Video verification is switched off on this server (VIDEO_VERIFICATION_ENABLED)."
        )
    if _verification_service is None:
        from app.modules.speech.service import build_stt_provider

        try:
            stt = build_stt_provider(settings)
        except Exception as exc:  # noqa: BLE001 - any provider failure means "no STT"
            logger.warning(
                "Speech-to-text unavailable for verification",
                extra={"error": type(exc).__name__, "detail": str(exc)[:300]},
            )
            stt = None
        _verification_service = VerificationService(
            settings, stt_provider=stt, store=build_session_store(settings)
        )
    return _verification_service


async def _read_limited(upload: UploadFile, limit_mb: int, what: str) -> bytes:
    """Read an upload in chunks, stopping as soon as it passes the size limit."""
    limit = limit_mb * 1024 * 1024
    if upload.size is not None and upload.size > limit:
        raise InvalidVerificationMediaError(
            f"The {what} is larger than {limit_mb}MB.", status_code=413
        )
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(1024 * 1024):
        total += len(chunk)
        if total > limit:
            raise InvalidVerificationMediaError(
                f"The {what} is larger than {limit_mb}MB.", status_code=413
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_prompt_events(raw: str | None) -> list[PromptEvent]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            raise ValueError("prompt_events must be a JSON array")
        return [PromptEvent.model_validate(item) for item in items]
    except (ValueError, ValidationError) as exc:
        logger.info("Invalid prompt_events", extra={"error": str(exc)[:200]})
        raise InvalidVerificationMediaError(
            'prompt_events must be a JSON array of {"step": int, "shown_at": seconds}.'
        )


@router.post("/sessions")
async def create_session(
    request: CreateSessionRequest,
    service: VerificationService = Depends(get_verification_service),
):
    """Start a verification session and return the random challenge to show the user."""
    session = service.create_session(request.subject_id, request.language)
    return success_response(
        message="Verification session created", data=session.model_dump(mode="json")
    )


@router.post("/sessions/{session_id}/submit")
async def submit_video(
    session_id: str,
    subject_id: Annotated[str, Form(description="Must match the session's subject_id")],
    video: Annotated[UploadFile, File(description="Recorded selfie video (webm, mp4, mov, mkv)")],
    reference_image: Annotated[
        UploadFile | None, File(description="Optional profile or ID photo to match against")
    ] = None,
    prompt_events: Annotated[
        str | None,
        Form(
            description='Optional JSON: [{"step": 0, "shown_at": 1.2}, ...] in seconds from recording start'
        ),
    ] = None,
    service: VerificationService = Depends(get_verification_service),
):
    """Verify a recorded attempt. The session is used up by this call whatever the outcome."""
    service.ensure_available()
    service.video_format(video.filename or "video.webm")
    events = _parse_prompt_events(prompt_events)
    settings = service.settings
    video_bytes = await _read_limited(video, settings.VERIFICATION_MAX_VIDEO_SIZE_MB, "video")
    reference_bytes = (
        await _read_limited(
            reference_image, settings.VERIFICATION_MAX_IMAGE_SIZE_MB, "reference image"
        )
        if reference_image is not None
        else None
    )
    result = await service.verify(
        session_id=session_id,
        subject_id=subject_id,
        video=video_bytes,
        filename=video.filename or "video.webm",
        reference_image=reference_bytes,
        prompt_events=events,
    )
    return success_response(message="Verification completed", data=result.model_dump(mode="json"))
