"""Local speech-to-text with faster-whisper (free, runs on this machine)."""

import asyncio
import os
import tempfile

from app.common.exceptions import ProviderUnavailableError
from app.common.logger import get_logger
from app.modules.speech.models import TranscriptionResult

from .base import STTProvider
from .segment_filter import join_real_speech

logger = get_logger(__name__)


class LocalSTTProvider(STTProvider):
    """faster-whisper on the CPU. The model downloads on first use."""

    def __init__(self, model_path: str, model_size: str = "base"):
        self.model_path = model_path
        self.model_size = model_size
        self._model = None

    @property
    def name(self) -> str:
        return "local"

    def _load_model(self):
        """Load the Whisper model once.

        Returns:
            The faster-whisper model.

        Raises:
            ProviderUnavailableError: If faster-whisper is missing or the model
                cannot be loaded.
        """
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError:
                raise ProviderUnavailableError(
                    "local", "faster-whisper is not installed (pip install faster-whisper)"
                )
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device="cpu",
                    compute_type="int8",
                    download_root=self.model_path,
                )
            except Exception as e:
                raise ProviderUnavailableError("local", f"Failed to load model: {e}")
            logger.info(
                "Loaded faster-whisper model",
                extra={"model_size": self.model_size, "model_path": self.model_path},
            )
        return self._model

    async def transcribe(
        self,
        audio_data: bytes,
        filename: str,
        language: str | None = None,
    ) -> TranscriptionResult:
        model = self._load_model()

        def _run() -> TranscriptionResult:
            tmp = tempfile.NamedTemporaryFile(  # noqa: SIM115
                suffix=f".{filename.split('.')[-1]}", delete=False
            )
            try:
                tmp.write(audio_data)
                tmp.close()
                kwargs = {"language": language} if language else {}
                # vad_filter skips silence before Whisper sees it, the main
                # cause of "Thank you for watching."-style hallucinations.
                segments, info = model.transcribe(
                    tmp.name,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    **kwargs,
                )
                return TranscriptionResult(
                    text=join_real_speech(list(segments)),
                    language=info.language,
                    duration_seconds=info.duration,
                    provider=self.name,
                )
            finally:
                os.unlink(tmp.name)

        return await asyncio.to_thread(_run)
