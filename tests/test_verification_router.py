"""Tests for the /api/v1/verification endpoints."""

import importlib
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.verification.router import get_verification_service
from tests.test_verification_service import DIGIT_WORDS, Harness, make_settings

# The package re-exports the APIRouter as ``router``, hiding the submodule of that name.
verification_router = importlib.import_module("app.modules.verification.router")


@pytest.fixture
def harness():
    return Harness()


@pytest.fixture
def api(harness):
    app.dependency_overrides[get_verification_service] = lambda: harness.service
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _create(api, subject="user-1", language="en"):
    return api.post(
        "/api/v1/verification/sessions", json={"subject_id": subject, "language": language}
    )


class TestCreateSessionEndpoint:
    def test_creates_session(self, api):
        response = _create(api)
        assert response.status_code == 200
        body = response.json()
        assert body["status"] is True
        data = body["data"]
        assert data["subject_id"] == "user-1"
        assert len(data["challenge"]["actions"]) == 2
        assert len(data["challenge"]["digits"]) == 4
        assert data["challenge"]["steps"][-1]["type"] == "speak_digits"

    def test_rejects_unsupported_language(self, api):
        response = _create(api, language="xx")
        assert response.status_code == 400
        assert response.json()["status"] is False

    def test_requires_subject(self, api):
        response = api.post("/api/v1/verification/sessions", json={"language": "en"})
        assert response.status_code == 422

    def test_disabled_returns_503(self):
        h = Harness(make_settings(VIDEO_VERIFICATION_ENABLED=False))
        app.dependency_overrides[get_verification_service] = lambda: h.service
        try:
            with TestClient(app) as client:
                response = _create(client)
            assert response.status_code == 503
            assert "switched off" in response.json()["message"]
        finally:
            app.dependency_overrides.clear()


class TestSubmitEndpoint:
    def _submit(self, api, session_id, subject="user-1", **extra):
        files = {"video": ("clip.webm", b"video-bytes", "video/webm")}
        if "reference" in extra:
            files["reference_image"] = ("me.jpg", extra.pop("reference"), "image/jpeg")
        data = {"subject_id": subject}
        data.update(extra)
        return api.post(
            f"/api/v1/verification/sessions/{session_id}/submit", data=data, files=files
        )

    def _prepare(self, api, harness):
        session = _create(api).json()["data"]
        from app.modules.verification.models import HeadAction
        from tests.verification_helpers import build, segments_for

        harness.scenario = build(
            segments_for([HeadAction(a) for a in session["challenge"]["actions"]])
        )
        harness.transcript = " ".join(DIGIT_WORDS[int(d)] for d in session["challenge"]["digits"])
        return session

    def test_genuine_attempt_is_approved(self, api, harness):
        session = self._prepare(api, harness)
        response = self._submit(api, session["session_id"], reference=b"photo")
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["decision"] == "approved"
        assert data["checks"]["reference_match"]["status"] == "passed"
        assert data["processing_ms"] >= 0

    def test_prompt_events_are_accepted(self, api, harness):
        session = self._prepare(api, harness)
        events = json.dumps([{"step": 0, "shown_at": 0.5}])
        response = self._submit(api, session["session_id"], prompt_events=events)
        assert response.status_code == 200
        assert response.json()["data"]["checks"]["prompt_timing"]["status"] in {"passed", "warning"}

    @pytest.mark.parametrize("bad", ["not json", '{"step": 0}', '[{"step": -1, "shown_at": 1}]'])
    def test_invalid_prompt_events(self, api, harness, bad):
        session = self._prepare(api, harness)
        response = self._submit(api, session["session_id"], prompt_events=bad)
        assert response.status_code == 400
        assert "prompt_events" in response.json()["message"]

    def test_unknown_session_is_404(self, api, harness):
        response = self._submit(api, "does-not-exist")
        assert response.status_code == 404

    def test_wrong_subject_is_403(self, api, harness):
        session = self._prepare(api, harness)
        response = self._submit(api, session["session_id"], subject="someone-else")
        assert response.status_code == 403

    def test_replayed_video_is_409(self, api, harness):
        first = self._prepare(api, harness)
        assert self._submit(api, first["session_id"]).status_code == 200
        second = self._prepare(api, harness)
        assert self._submit(api, second["session_id"]).status_code == 409


class TestApiKeyGate:
    def test_requires_key_when_configured(self, harness):
        from app.config import get_settings

        secured = make_settings(API_KEY="secret")
        app.dependency_overrides[get_verification_service] = lambda: harness.service
        app.dependency_overrides[get_settings] = lambda: secured
        try:
            with TestClient(app) as client:
                assert _create(client).status_code == 401
                ok = client.post(
                    "/api/v1/verification/sessions",
                    json={"subject_id": "u", "language": "en"},
                    headers={"X-API-Key": "secret"},
                )
                assert ok.status_code == 200
        finally:
            app.dependency_overrides.clear()


class TestServiceFactory:
    def test_builds_once_with_the_audio_stt_provider(self):
        stt = MagicMock(name="stt")
        with (
            patch.object(verification_router, "_verification_service", None),
            patch("app.modules.speech.service.build_stt_provider", return_value=stt),
        ):
            first = get_verification_service(make_settings())
            second = get_verification_service(make_settings())
        assert first is second
        assert first._stt is stt

    def test_disabled_builds_nothing(self):
        # Review finding: a switched-off server still built the STT provider
        # and answered 502 when it had no OpenAI key.
        from app.common.exceptions import VerificationUnavailableError

        with (
            patch.object(verification_router, "_verification_service", None),
            patch("app.modules.speech.service.build_stt_provider") as build_audio,
            pytest.raises(VerificationUnavailableError),
        ):
            get_verification_service(make_settings(VIDEO_VERIFICATION_ENABLED=False))
        build_audio.assert_not_called()

    def test_stt_that_cannot_be_built_leaves_digits_unchecked(self):
        with (
            patch.object(verification_router, "_verification_service", None),
            patch(
                "app.modules.speech.service.build_stt_provider",
                side_effect=RuntimeError("API key not configured"),
            ),
        ):
            service = get_verification_service(make_settings())
        assert service._stt is None

    def test_local_stt_builds_without_an_openai_key(self):
        # Local STT must not depend on OpenAI credentials, or every genuine
        # user would silently go to review (speech_recognition_unavailable).
        with patch.object(verification_router, "_verification_service", None):
            service = get_verification_service(
                make_settings(STT_PROVIDER="local", TTS_PROVIDER="openai", OPENAI_API_KEY="")
            )
        assert service._stt is not None
        assert service._stt.name == "local"


class TestUploadLimits:
    def _submit(self, api, session_id, video, name="clip.webm"):
        return api.post(
            f"/api/v1/verification/sessions/{session_id}/submit",
            data={"subject_id": "user-1"},
            files={"video": (name, video, "video/webm")},
        )

    def test_oversized_video_is_413_and_keeps_the_session(self, api, harness):
        harness.settings.VERIFICATION_MAX_VIDEO_SIZE_MB = 1  # type: ignore[assignment]
        session = _create(api).json()["data"]
        harness.follow(harness.service._store._sessions[session["session_id"]])
        response = self._submit(api, session["session_id"], b"x" * (1024 * 1024 + 1))
        assert response.status_code == 413
        assert self._submit(api, session["session_id"], b"small").status_code == 200

    def test_unsupported_format_is_refused_before_reading(self, api, harness):
        session = _create(api).json()["data"]
        response = self._submit(api, session["session_id"], b"MZ...", name="a.exe")
        assert response.status_code == 400
        assert "not supported" in response.json()["message"]

    def test_invalid_prompt_events_do_not_echo_parser_internals(self, api, harness):
        session = _create(api).json()["data"]
        response = api.post(
            f"/api/v1/verification/sessions/{session['session_id']}/submit",
            data={"subject_id": "user-1", "prompt_events": '[{"step": "x"}]'},
            files={"video": ("clip.webm", b"v", "video/webm")},
        )
        assert response.status_code == 400
        assert "validation error" not in response.json()["message"].lower()


class TestHealth:
    @pytest.mark.parametrize(
        "enabled,installed,expected",
        [(False, True, "disabled"), (True, True, "enabled"), (True, False, "unavailable")],
    )
    def test_reports_whether_the_feature_can_run(self, enabled, installed, expected):
        from app.config import get_settings

        app.dependency_overrides[get_settings] = lambda: make_settings(
            VIDEO_VERIFICATION_ENABLED=enabled
        )
        try:
            with (
                patch("app.modules.verification.vision.vision_installed", return_value=installed),
                TestClient(app) as client,
            ):
                body = client.get("/api/v1/health").json()
            assert body["data"]["providers"]["video_verification"] == expected
        finally:
            app.dependency_overrides.clear()

    def test_vision_installed_needs_models(self, tmp_path):
        from app.modules.verification.vision import vision_installed

        assert vision_installed(make_settings(VERIFICATION_MODELS_DIR=str(tmp_path))) is False
