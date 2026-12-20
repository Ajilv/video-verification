"""End-to-end video verification with the real ffmpeg, MediaPipe and OpenCV models.

Opt-in: run with ``--run-integration`` and point ``VERIFICATION_TEST_MODELS_DIR``
at a folder holding the three model files (``scripts/download_models.py``)
and ``VERIFICATION_TEST_FACE_IMAGE`` at a face photo with the head turned about
10-20 degrees to one side (a fully frontal photo will not work: the "turn" below
is made by mirroring, so the yaw swing is twice the photo's own yaw and must pass
the 15 degree turn threshold). Requires the packages in
``requirements-vision.txt`` and ffmpeg on PATH.

The clip is built from a single photo: the head turn is simulated by showing
the photo mirrored, and a syllable-rhythm tone stands in for the voice. That
makes it a photo attack by construction, which is exactly what the lip-sync
check must catch: the head "turns" and identity holds, but the mouth never moves.
"""

import math
import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

from app.modules.verification.models import Challenge, CheckStatus, Decision, HeadAction
from app.modules.verification.service import VerificationService
from app.modules.verification.store import InMemorySessionStore
from tests.test_verification_service import make_settings

MODELS_DIR = os.environ.get("VERIFICATION_TEST_MODELS_DIR", "")
FACE_IMAGE = os.environ.get("VERIFICATION_TEST_FACE_IMAGE", "")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH"),
    pytest.mark.skipif(
        not MODELS_DIR or not FACE_IMAGE, reason="test models/face image not configured"
    ),
]


def _write_voice(
    path: Path, seconds: float, speech: tuple[float, float], rate: int = 16000
) -> None:
    frames = bytearray()
    for i in range(int(seconds * rate)):
        t = i / rate
        level = 0.0
        if speech[0] <= t < speech[1]:
            syllable = 0.5 + 0.5 * math.sin(2 * math.pi * 3.3 * (t - speech[0]))
            level = 0.4 * syllable * math.sin(2 * math.pi * 180 * t)
        frames += struct.pack("<h", int(level * 32767))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


def _build_clip(tmp: Path, face: Path) -> Path:
    """Rest on the mirrored photo, 'turn' to the original, return, then 'speak'."""
    import cv2

    image = cv2.imread(str(face))
    assert image is not None, f"cannot read {face}"
    image = cv2.resize(image, (480, int(image.shape[0] * 480 / image.shape[1])))
    mirrored = cv2.flip(image, 1)
    cv2.imwrite(str(tmp / "a.png"), mirrored)
    cv2.imwrite(str(tmp / "b.png"), image)
    # (image, seconds): rest, turn, rest, speak, rest
    plan = [("a", 1.5), ("b", 1.2), ("a", 1.0), ("a", 2.5), ("a", 0.5)]
    concat = tmp / "list.txt"
    concat.write_text(
        "".join(f"file '{name}.png'\nduration {sec}\n" for name, sec in plan) + "file 'a.png'\n"
    )
    total = sum(sec for _, sec in plan)
    _write_voice(tmp / "voice.wav", total, (3.7, 6.2))
    clip = tmp / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat),
            "-i",
            str(tmp / "voice.wav"),
            "-vf",
            "fps=25,scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-shortest",
            str(clip),
        ],
        check=True,
        cwd=tmp,
    )
    return clip


class _FakeStt:
    async def transcribe(self, audio_bytes, filename, language):
        from app.modules.speech.models import TranscriptionResult

        assert audio_bytes.startswith(b"RIFF")
        return TranscriptionResult(text="four seven two nine", provider="fake")


async def test_photo_attack_is_rejected_by_lip_sync(tmp_path):
    clip = _build_clip(tmp_path, Path(FACE_IMAGE))
    settings = make_settings(VERIFICATION_MODELS_DIR=MODELS_DIR, VERIFICATION_ACTION_COUNT=1)
    store = InMemorySessionStore()
    service = VerificationService(settings, stt_provider=_FakeStt(), store=store)  # type: ignore[arg-type]
    session = store.create(
        "user-1", "en", Challenge(actions=[HeadAction.TURN_LEFT], digits="4729"), 120
    )

    result = await service.verify(
        session_id=session.session_id,
        subject_id="user-1",
        video=clip.read_bytes(),
        filename="clip.mp4",
        reference_image=Path(FACE_IMAGE).read_bytes(),
    )
    checks = result.checks
    print({name: (c.status.value, c.reason) for name, c in checks.items()})

    # The real pipeline measured everything...
    assert checks["media"].status == CheckStatus.PASSED
    assert checks["face_presence"].status == CheckStatus.PASSED
    assert checks["head_movements"].status == CheckStatus.PASSED, checks["head_movements"].details
    assert checks["speech"].status == CheckStatus.PASSED
    assert checks["spoken_digits"].status == CheckStatus.PASSED
    assert checks["identity_consistency"].status == CheckStatus.PASSED, checks[
        "identity_consistency"
    ]
    assert checks["reference_match"].status == CheckStatus.PASSED, checks["reference_match"]
    # ...and the still mouth gives the photo away.
    assert checks["lip_sync"].reason == "mouth_not_moving", checks["lip_sync"]
    assert result.decision == Decision.REJECTED
