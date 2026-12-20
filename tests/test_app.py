"""Tests for the standalone service shell: settings, STT factory, app routes."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.common.exceptions import ProviderUnavailableError
from app.config import Settings, get_settings
from app.main import app
from app.modules.speech.service import build_stt_provider


class TestApiKeyRule:
    def test_development_runs_without_a_key(self):
        assert Settings(ENVIRONMENT="development", API_KEY="").API_KEY == ""

    def test_production_refuses_to_start_without_a_key(self):
        with pytest.raises(ValidationError, match="API_KEY is not set"):
            Settings(ENVIRONMENT="production", API_KEY="")

    def test_production_without_a_key_needs_explicit_opt_in(self):
        settings = Settings(ENVIRONMENT="production", API_KEY="", ALLOW_NO_API_KEY=True)
        assert settings.ALLOW_NO_API_KEY is True

    def test_production_with_a_key_starts(self):
        assert Settings(ENVIRONMENT="production", API_KEY="k").API_KEY == "k"

    def test_list_settings_are_split_and_normalised(self):
        settings = Settings(
            VERIFICATION_LANGUAGES=" EN, hi ,", CORS_ALLOW_ORIGINS="http://a, http://b"
        )
        assert settings.verification_languages_list == ["en", "hi"]
        assert settings.cors_allow_origins_list == ["http://a", "http://b"]


class TestSttFactory:
    def test_local_is_the_default_and_loads_lazily(self):
        provider = build_stt_provider(Settings())
        assert provider.name == "local"

    def test_openai_needs_a_key(self):
        with pytest.raises(ProviderUnavailableError, match="API key not configured"):
            build_stt_provider(Settings(STT_PROVIDER="openai", OPENAI_API_KEY=""))

    def test_openai_with_a_key(self):
        provider = build_stt_provider(Settings(STT_PROVIDER="openai", OPENAI_API_KEY="sk-test"))
        assert provider.name == "openai"

    def test_unknown_provider(self):
        with pytest.raises(ValueError, match="Unknown STT provider"):
            build_stt_provider(Settings(), provider="nope")


class TestRoutes:
    def _client(self, **overrides):
        app.dependency_overrides[get_settings] = lambda: Settings(**overrides)
        return TestClient(app)

    def teardown_method(self):
        app.dependency_overrides.clear()

    def test_test_page_is_served_in_development(self):
        response = self._client(ENVIRONMENT="development").get("/test")
        assert response.status_code == 200
        assert "Video Verification Tester" in response.text

    def test_test_page_is_hidden_outside_development(self):
        response = self._client(ENVIRONMENT="production", API_KEY="k").get("/test")
        assert response.status_code == 404

    def test_errors_use_the_envelope(self):
        response = self._client(VIDEO_VERIFICATION_ENABLED=False).post(
            "/api/v1/verification/sessions", json={"subject_id": "u1"}
        )
        assert response.status_code == 503
        body = response.json()
        assert body["status"] is False
        assert "switched off" in body["message"]

    def test_health_needs_no_key(self):
        response = self._client(ENVIRONMENT="production", API_KEY="k").get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["data"]["service"] == "video-verification"
