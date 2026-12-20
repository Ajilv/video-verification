"""Speech-to-text result."""

from pydantic import BaseModel


class TranscriptionResult(BaseModel):
    """What a provider heard."""

    text: str
    language: str | None = None
    duration_seconds: float | None = None
    provider: str
