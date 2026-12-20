"""Builds the configured speech-to-text provider."""

from app.config import Settings
from app.modules.speech.providers.base import STTProvider


def build_stt_provider(settings: Settings, provider: str | None = None) -> STTProvider:
    """Build the speech-to-text provider named by ``STT_PROVIDER``.

    Args:
        settings: Application settings.
        provider: Override for ``settings.STT_PROVIDER``.

    Returns:
        The provider. The local one loads its model lazily, on first use.

    Raises:
        ProviderUnavailableError: If the provider cannot be used.
        ValueError: If the provider name is unknown.
    """
    provider = provider or settings.STT_PROVIDER
    if provider == "openai":
        from app.modules.speech.providers.openai_provider import OpenAISTTProvider

        return OpenAISTTProvider(
            api_key=settings.OPENAI_API_KEY, model=settings.OPENAI_WHISPER_MODEL
        )
    if provider == "local":
        from app.modules.speech.providers.local_provider import LocalSTTProvider

        return LocalSTTProvider(
            model_path=settings.WHISPER_MODEL_PATH, model_size=settings.WHISPER_MODEL_SIZE
        )
    raise ValueError(f"Unknown STT provider: {provider}")
