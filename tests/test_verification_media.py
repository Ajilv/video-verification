"""Tests for media decoding and the vision helpers that need no models."""

import math
import shutil
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import pytest

from app.common.exceptions import InvalidVerificationMediaError, VerificationUnavailableError
from app.modules.verification import media
from app.modules.verification.vision import (
    check_vision_available,
    model_paths,
    yaw_pitch_from_matrix,
)
from tests.test_verification_service import make_settings


class TestPcmHelpers:
    def test_pcm16_to_samples(self):
        pcm = (16384).to_bytes(2, "little", signed=True) + (-32768).to_bytes(
            2, "little", signed=True
        )
        assert media.pcm16_to_samples(pcm + b"\x01") == [0.5, -1.0]

    def test_pcm16_to_wav(self):
        wav = media.pcm16_to_wav(b"\x00\x00" * 160)
        with wave.open(BytesIO(wav)) as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            assert w.getnframes() == 160


class TestFindFfmpeg:
    def test_missing_ffmpeg(self, monkeypatch):
        monkeypatch.setattr(media.shutil, "which", lambda _name: None)
        with pytest.raises(VerificationUnavailableError):
            media.find_ffmpeg()


class FakeRun:
    """Stands in for ffmpeg: writes frames and returns audio."""

    def __init__(self, frames=3, frame_rc=0, audio_rc=0, audio=b"\x00\x10" * 1600):
        self.frames, self.frame_rc, self.audio_rc, self.audio = frames, frame_rc, audio_rc, audio
        self.calls = []

    def __call__(self, cmd, timeout):
        self.calls.append(cmd)
        if "-an" in cmd:
            out = Path(cmd[-1]).parent
            for i in range(self.frames):
                (out / f"f_{i + 1:05d}.jpg").write_bytes(b"jpg")
            return subprocess.CompletedProcess(cmd, self.frame_rc, b"", b"")
        return subprocess.CompletedProcess(cmd, self.audio_rc, self.audio, b"")


@pytest.fixture
def fake_ffmpeg(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda _name: "ffmpeg")

    def install(**kwargs):
        runner = FakeRun(**kwargs)
        monkeypatch.setattr(media, "_run", runner)
        return runner

    return install


class TestDecodeMedia:
    def test_frames_and_audio(self, fake_ffmpeg):
        runner = fake_ffmpeg(frames=25)
        with media.decode_media(b"video", "webm", fps=10, max_duration=30) as bundle:
            assert len(bundle.frames) == 25
            assert bundle.frame_times[1] == pytest.approx(0.1)
            assert all(Path(p).is_file() for p in bundle.frames)
            assert bundle.duration == 2.5
            assert bundle.audio_rate == 16000
            assert len(bundle.audio_samples) == 1600
            assert bundle.wav_bytes.startswith(b"RIFF")
            kept = bundle.frames[0]
        assert not Path(kept).exists(), "temporary media must be deleted"
        assert any("fps=10" in arg for arg in runner.calls[0])

    def test_video_without_audio_track(self, fake_ffmpeg):
        fake_ffmpeg(frames=5, audio_rc=1, audio=b"")
        with media.decode_media(b"video", "mp4", fps=10, max_duration=30) as bundle:
            assert bundle.audio_samples == []
            assert bundle.wav_bytes == b""

    def test_unreadable_video(self, fake_ffmpeg):
        fake_ffmpeg(frames=0, frame_rc=1)
        with (
            pytest.raises(InvalidVerificationMediaError) as exc,
            media.decode_media(b"junk", "webm", fps=10, max_duration=30),
        ):
            pass
        assert exc.value.status_code == 422

    def test_audio_only_file(self, fake_ffmpeg):
        fake_ffmpeg(frames=0, frame_rc=0)
        with (
            pytest.raises(InvalidVerificationMediaError, match="no picture"),
            media.decode_media(b"audio", "webm", fps=10, max_duration=30),
        ):
            pass

    def test_timeout(self, monkeypatch):
        def boom(*_args, **_kwargs):
            raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=1)

        monkeypatch.setattr(media.subprocess, "run", boom)
        with pytest.raises(InvalidVerificationMediaError) as exc:
            media._run(["ffmpeg"], 1)
        assert exc.value.status_code == 422


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
class TestDecodeMediaWithRealFfmpeg:
    def test_decodes_a_generated_clip(self, tmp_path):
        clip = tmp_path / "clip.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x240:rate=25:duration=3",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=300:duration=3",
                "-shortest",
                "-pix_fmt",
                "yuv420p",
                str(clip),
            ],
            check=True,
        )
        with media.decode_media(clip.read_bytes(), "mp4", fps=10, max_duration=30) as bundle:
            assert 28 <= len(bundle.frames) <= 31
            assert len(bundle.audio_samples) == pytest.approx(48000, rel=0.05)
            peak = max(abs(s) for s in bundle.audio_samples)
            assert peak > 0.05


def _rotation(yaw_deg: float, pitch_deg: float):
    """Forward vector for a head turned by yaw (towards +x) and pitched up (+y)."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    fx, fy, fz = math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)
    return [[1, 0, fx, 0], [0, 1, fy, 0], [0, 0, fz, 0], [0, 0, 0, 1]]


class TestYawPitch:
    def test_frontal(self):
        assert yaw_pitch_from_matrix(_rotation(0, 0), False) == pytest.approx((0.0, 0.0), abs=1e-6)

    def test_turn_towards_image_right_is_users_left(self):
        yaw, pitch = yaw_pitch_from_matrix(_rotation(30, 0), mirrored=False)
        assert yaw == pytest.approx(30, abs=1e-6)
        assert pitch == pytest.approx(0, abs=1e-6)

    def test_mirrored_input_flips_yaw(self):
        yaw, _ = yaw_pitch_from_matrix(_rotation(30, 0), mirrored=True)
        assert yaw == pytest.approx(-30, abs=1e-6)

    def test_pitch_up(self):
        _, pitch = yaw_pitch_from_matrix(_rotation(0, 20), mirrored=False)
        assert pitch == pytest.approx(20, abs=1e-6)


class TestModelFiles:
    def test_model_paths(self):
        paths = model_paths(make_settings(VERIFICATION_MODELS_DIR="/models"))
        assert paths["landmarker"].name == "face_landmarker.task"
        assert paths["detector"].name.startswith("face_detection_yunet")
        assert paths["recognizer"].name.startswith("face_recognition_sface")

    def test_missing_models_or_packages_are_reported(self, tmp_path):
        with pytest.raises(VerificationUnavailableError):
            check_vision_available(make_settings(VERIFICATION_MODELS_DIR=str(tmp_path)))

    def test_all_present(self, tmp_path):
        pytest.importorskip("cv2")
        pytest.importorskip("mediapipe")
        settings = make_settings(VERIFICATION_MODELS_DIR=str(tmp_path))
        for path in model_paths(settings).values():
            path.write_bytes(b"model")
        check_vision_available(settings)
