"""OpenAI Whisper API speech-to-text (paid, needs OPENAI_API_KEY)."""

import io
from typing import Any

from app.common.exceptions import ProviderUnavailableError, TranscriptionError
from app.common.logger import get_logger
from app.modules.speech.models import TranscriptionResult

from .base import STTProvider
from .segment_filter import join_real_speech

logger = get_logger(__name__)


class OpenAISTTProvider(STTProvider):
    """Speech-to-text through OpenAI's hosted Whisper."""

    def __init__(self, api_key: str, model: str = "whisper-1"):
        if not api_key:
            raise ProviderUnavailableError("openai", "API key not configured")
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise ProviderUnavailableError("openai", "the openai package is not installed")
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    @property
    def name(self) -> str:
        return "openai"

    async def transcribe(
        self,
        audio_data: bytes,
        filename: str,
        language: str | None = None,
    ) -> TranscriptionResult:
        try:
            audio_file = io.BytesIO(audio_data)
            audio_file.name = filename
            kwargs: dict[str, Any] = {"model": self.model, "file": audio_file, "temperature": 0}
            if language:
                kwargs["language"] = language
            # Only whisper-1 returns per-segment no_speech_prob, which
            # join_real_speech needs to drop silence hallucinations.
            if self.model == "whisper-1":
                kwargs["response_format"] = "verbose_json"
            response = await self.client.audio.transcriptions.create(**kwargs)
            segments = getattr(response, "segments", None)
            text = (
                join_real_speech(segments)
                if isinstance(segments, list) and segments
                else response.text
            )
            return TranscriptionResult(text=text, language=language, provider=self.name)
        except Exception as e:
            logger.error("OpenAI transcription failed", extra={"error": str(e)})
            raise TranscriptionError(f"OpenAI transcription failed: {e}")
