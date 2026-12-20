"""The interface every speech-to-text provider implements."""

from abc import ABC, abstractmethod

from app.modules.speech.models import TranscriptionResult


class STTProvider(ABC):
    """Abstract base class for speech-to-text providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name identifier."""

    @abstractmethod
    async def transcribe(
        self,
        audio_data: bytes,
        filename: str,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe audio to text.

        Args:
            audio_data: Raw audio bytes.
            filename: Original filename (used to determine the format).
            language: Optional ISO 639-1 language code.

        Returns:
            The transcription and its metadata.
        """
