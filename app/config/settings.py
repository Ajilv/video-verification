"""Environment-backed configuration."""

import logging
from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """All settings, read from the environment or a ``.env`` file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Application
    APP_NAME: str = "video-verification"
    APP_VERSION: str = "0.1.0"
    PORT: int = 8000
    ENVIRONMENT: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: str = "info"
    CORS_ALLOW_ORIGINS: str = ""

    # Callers must send this in an X-API-Key header. Empty means no check,
    # which is refused outside development unless ALLOW_NO_API_KEY is set.
    API_KEY: str = ""
    ALLOW_NO_API_KEY: bool = False

    # Speech-to-text for the spoken digits. "local" runs faster-whisper on this
    # machine (free, audio never leaves the server); "openai" sends the audio
    # to OpenAI's Whisper API (paid, needs OPENAI_API_KEY).
    STT_PROVIDER: Literal["local", "openai"] = "local"
    OPENAI_API_KEY: str = ""
    OPENAI_WHISPER_MODEL: str = "whisper-1"
    WHISPER_MODEL_PATH: str = "./models/whisper"
    WHISPER_MODEL_SIZE: str = "base"

    # Video verification (selfie video: head-turn challenge, spoken digits, face match)
    VIDEO_VERIFICATION_ENABLED: bool = True
    VERIFICATION_MODELS_DIR: str = "./models/verification"
    VERIFICATION_FACE_LANDMARKER_MODEL: str = "face_landmarker.task"
    VERIFICATION_FACE_DETECTOR_MODEL: str = "face_detection_yunet_2023mar.onnx"
    VERIFICATION_FACE_RECOGNIZER_MODEL: str = "face_recognition_sface_2021dec.onnx"
    # A session is single-use and must be submitted before it expires. Long
    # enough to record and upload a short clip, short enough that a challenge
    # cannot be studied and faked offline.
    VERIFICATION_SESSION_TTL_SECONDS: int = Field(default=180, ge=30, le=3600)
    VERIFICATION_MAX_VIDEO_SIZE_MB: int = Field(default=20, ge=1, le=200)
    VERIFICATION_MAX_IMAGE_SIZE_MB: int = Field(default=5, ge=1, le=50)
    VERIFICATION_SUPPORTED_VIDEO_FORMATS: str = "webm,mp4,mov,mkv"
    VERIFICATION_MIN_DURATION_SECONDS: float = Field(default=3.0, ge=0.5, le=60)
    VERIFICATION_MAX_DURATION_SECONDS: float = Field(default=30.0, ge=3, le=120)
    VERIFICATION_ANALYSIS_FPS: int = Field(default=10, ge=5, le=30)
    VERIFICATION_ACTION_COUNT: int = Field(default=2, ge=1, le=3)
    VERIFICATION_DIGIT_COUNT: int = Field(default=4, ge=3, le=8)
    # Languages a session may ask the digits to be spoken in.
    VERIFICATION_LANGUAGES: str = "en,ar,hi,ur,es,fr,de,it,pt,ru"
    # Starting values. Calibrate on real, consented recordings before relying
    # on them — see docs/DESIGN.md.
    VERIFICATION_TURN_THRESHOLD_DEGREES: float = Field(default=15.0, gt=0, le=60)
    VERIFICATION_PITCH_THRESHOLD_DEGREES: float = Field(default=12.0, gt=0, le=60)
    VERIFICATION_MAX_EXTRA_HEAD_MOVES: int = Field(default=1, ge=0, le=5)
    # True when the client records the mirrored selfie preview rather than the
    # raw camera frames. Flips which way counts as the user's left.
    VERIFICATION_MIRRORED_INPUT: bool = False
    VERIFICATION_MIN_SINGLE_FACE_RATIO: float = Field(default=0.85, ge=0, le=1)
    VERIFICATION_FACE_MATCH_THRESHOLD: float = Field(default=0.363, gt=0, lt=1)
    VERIFICATION_LIPSYNC_MIN_CORRELATION: float = Field(default=0.3, ge=0, lt=1)
    VERIFICATION_MIN_SPEECH_SECONDS: float = Field(default=0.5, gt=0, le=10)
    VERIFICATION_DIGIT_MAX_EDITS: int = Field(default=1, ge=0, le=3)
    VERIFICATION_MAX_CONCURRENT: int = Field(default=2, ge=1, le=32)
    VERIFICATION_PROCESSING_TIMEOUT_SECONDS: int = Field(default=90, ge=5, le=600)
    # Development only: return per-frame traces (head angles, mouth, loudness,
    # transcript) for calibration. Ignored outside ENVIRONMENT=development.
    VERIFICATION_DEBUG_TRACES: bool = False

    # Attempt limit: at most this many sessions per subject in the window.
    # Stops someone retrying endlessly until a weak attack gets through.
    VERIFICATION_MAX_ATTEMPTS: int = Field(default=5, ge=1, le=100)
    VERIFICATION_ATTEMPT_WINDOW_SECONDS: int = Field(default=900, ge=60, le=86400)

    # Shared store for sessions, replay fingerprints and attempt counts, so
    # several workers or replicas can serve the same sessions. Empty means an
    # in-memory store, which is correct for one worker only.
    # Example: redis://localhost:6379/0
    VERIFICATION_REDIS_URL: str = ""

    # Keep the video, reference photo and result of these decisions for a
    # person to check later. Empty VERIFICATION_EVIDENCE_DIR switches it off.
    # This stores biometric data: see docs/USER_GUIDE.md before enabling it.
    VERIFICATION_EVIDENCE_DIR: str = ""
    VERIFICATION_EVIDENCE_DECISIONS: str = "review"
    VERIFICATION_EVIDENCE_RETENTION_DAYS: int = Field(default=7, ge=1, le=365)

    # Prometheus metrics at /metrics: counts and timings only, no personal data.
    METRICS_ENABLED: bool = True

    @model_validator(mode="after")
    def _require_api_key_outside_development(self) -> "Settings":
        """Refuse to start without an API key outside development.

        Raises:
            ValueError: If no key is set in staging or production and
                ``ALLOW_NO_API_KEY`` was not set to say the network provides
                the gate instead.
        """
        if self.API_KEY:
            return self
        if self.ENVIRONMENT == "development":
            logger.warning("SECURITY: API_KEY is not set, so every caller is accepted.")
        elif self.ALLOW_NO_API_KEY:
            logger.warning(
                "SECURITY: running in %s with no API_KEY because ALLOW_NO_API_KEY is set.",
                self.ENVIRONMENT,
            )
        else:
            raise ValueError(
                f"API_KEY is not set (ENVIRONMENT={self.ENVIRONMENT}). Set API_KEY, or "
                f"ALLOW_NO_API_KEY=true if the network already restricts who can call this."
            )
        return self

    @property
    def cors_allow_origins_list(self) -> list[str]:
        """Origins allowed by CORS.

        Returns:
            The comma-separated ``CORS_ALLOW_ORIGINS`` as a list.
        """
        return [o.strip() for o in self.CORS_ALLOW_ORIGINS.split(",") if o.strip()]

    @property
    def verification_video_formats_list(self) -> list[str]:
        """Video container formats the verification endpoint accepts.

        Returns:
            Lower-case extensions such as ``["webm", "mp4"]``.
        """
        return [
            fmt.strip().lower()
            for fmt in self.VERIFICATION_SUPPORTED_VIDEO_FORMATS.split(",")
            if fmt.strip()
        ]

    @property
    def verification_languages_list(self) -> list[str]:
        """Languages a verification session may ask the digits to be spoken in.

        Returns:
            ISO 639-1 codes.
        """
        return [
            lang.strip().lower() for lang in self.VERIFICATION_LANGUAGES.split(",") if lang.strip()
        ]

    @property
    def verification_evidence_decisions_list(self) -> list[str]:
        """Decisions whose evidence is kept, when evidence saving is on.

        Returns:
            Lower-case decisions such as ``["review"]``.
        """
        return [
            d.strip().lower() for d in self.VERIFICATION_EVIDENCE_DECISIONS.split(",") if d.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, read once.

    Returns:
        The settings.
    """
    return Settings()
