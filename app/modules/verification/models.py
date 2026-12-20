"""Request, response and internal data models for video verification."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class HeadAction(StrEnum):
    """A head movement the user is asked to make.

    Directions are the user's own: ``turn_left`` means the user turns their
    head to their left, whatever the camera shows.
    """

    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    LOOK_UP = "look_up"


class Decision(StrEnum):
    """The overall outcome of a verification attempt."""

    APPROVED = "approved"
    REVIEW = "review"
    REJECTED = "rejected"


class CheckStatus(StrEnum):
    """The outcome of one check inside an attempt."""

    PASSED = "passed"
    FAILED = "failed"
    WARNING = "warning"
    SKIPPED = "skipped"


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------


class CreateSessionRequest(BaseModel):
    """Start a verification session for one subject."""

    subject_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Caller's id for the person being verified. The submission must repeat it.",
    )
    language: str = Field(
        "en",
        min_length=2,
        max_length=10,
        description="ISO 639-1 language the digits will be spoken in (locale tags like en-GB are accepted).",
    )


class ChallengeStep(BaseModel):
    """One instruction shown to the user, in order."""

    type: str = Field(..., description="'head_action' or 'speak_digits'")
    action: HeadAction | None = None
    digits: str | None = None
    instruction: str = Field(..., description="Default English wording. Translate on the client.")


class ChallengeResponse(BaseModel):
    """The randomised challenge the user must perform on camera."""

    actions: list[HeadAction]
    digits: str
    steps: list[ChallengeStep]


class SessionResponse(BaseModel):
    """A newly issued verification session."""

    session_id: str
    subject_id: str
    language: str
    expires_at: datetime
    challenge: ChallengeResponse


class PromptEvent(BaseModel):
    """When the client showed a step, in seconds from the start of the recording."""

    step: int = Field(..., ge=0, description="Index into challenge.steps")
    shown_at: float = Field(..., ge=0)


class CheckResult(BaseModel):
    """The outcome of one check, with the numbers behind it."""

    status: CheckStatus
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """The response to a submitted verification video."""

    session_id: str
    subject_id: str
    decision: Decision
    reasons: list[str]
    checks: dict[str, CheckResult]
    retry_allowed: bool
    processing_ms: int
    evidence_saved: bool = Field(
        default=False, description="True when the attempt was kept for human review"
    )
    debug: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Per-frame traces for calibration. Development only, and only with "
            "VERIFICATION_DEBUG_TRACES=true; always null in staging and production."
        ),
    )


# ---------------------------------------------------------------------------
# Internal data
# ---------------------------------------------------------------------------


@dataclass
class Challenge:
    """What the user was asked to do."""

    actions: list[HeadAction]
    digits: str


@dataclass
class VerificationSession:
    """A stored, single-use session."""

    session_id: str
    subject_id: str
    language: str
    challenge: Challenge
    created_at: float
    expires_at: float


@dataclass
class FrameObservation:
    """Face measurements for one analysed frame.

    Angles are in degrees. ``yaw`` is positive when the user's head is turned to
    the user's own left, ``pitch`` is positive when the user looks up. Both are
    ``None`` when no face was found.
    """

    t: float
    face_count: int
    yaw: float | None = None
    pitch: float | None = None
    jaw_open: float | None = None
    blink: float | None = None
    box: tuple[float, float, float, float] | None = None


@dataclass
class DetectedMove:
    """A head movement found in the video."""

    action: HeadAction
    start: float
    end: float
    peak_degrees: float


@dataclass
class MediaBundle:
    """Decoded media ready for analysis."""

    duration: float
    fps: float
    frame_times: list[float]
    audio_samples: list[float]
    audio_rate: int
    wav_bytes: bytes
    frames: list[Any] = field(default_factory=list)
