"""Errors the service raises. Each carries the HTTP status it maps to."""


class ServiceError(Exception):
    """Base class for every error this service turns into an HTTP response."""

    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)


# Speech-to-text


class ProviderUnavailableError(ServiceError):
    """A speech-to-text provider cannot be used (missing package, key or model)."""

    def __init__(self, provider: str, reason: str):
        super().__init__(f"Provider '{provider}' is unavailable: {reason}", status_code=503)


class TranscriptionError(ServiceError):
    """The speech-to-text provider failed on this audio."""

    def __init__(self, message: str = "Failed to transcribe audio"):
        super().__init__(message, status_code=502)


class UnsupportedLanguageError(ServiceError):
    """The requested language is not on the configured list."""

    def __init__(self, language: str, supported_languages: list[str]):
        message = (
            f"Language '{language}' is not supported. "
            f"Supported languages: {', '.join(supported_languages)}"
        )
        super().__init__(message, status_code=400)


# Video verification


class VerificationError(ServiceError):
    """Base exception for video verification errors."""


class VerificationUnavailableError(VerificationError):
    """Video verification is switched off or its dependencies are missing."""

    def __init__(self, reason: str = "Video verification is not available"):
        super().__init__(reason, status_code=503)


class VerificationSessionNotFoundError(VerificationError):
    """The session does not exist, has expired, or was already used."""

    def __init__(self) -> None:
        super().__init__(
            "Verification session not found, expired or already used. Start a new session.",
            status_code=404,
        )


class VerificationSubjectMismatchError(VerificationError):
    """The submission names a different subject than the session was issued to."""

    def __init__(self) -> None:
        super().__init__(
            "This verification session was issued for a different subject.", status_code=403
        )


class VerificationBusyError(VerificationError):
    """Too many verification sessions are open at once."""

    def __init__(self) -> None:
        super().__init__(
            "Too many verification sessions are open. Try again in a few minutes.",
            status_code=503,
        )


class VerificationRateLimitedError(VerificationError):
    """The subject started too many sessions in the attempt window."""

    def __init__(self, retry_after_seconds: int) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(
            "Too many verification attempts. Try again in "
            f"{max(1, round(retry_after_seconds / 60))} minute(s).",
            status_code=429,
        )


class InvalidVerificationMediaError(VerificationError):
    """The uploaded video or reference image cannot be used."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message, status_code=status_code)


class VerificationReplayError(VerificationError):
    """The exact same video file was submitted before."""

    def __init__(self) -> None:
        super().__init__(
            "This video was already submitted. Record a new video for each attempt.",
            status_code=409,
        )
