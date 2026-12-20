"""Vision adapters: MediaPipe for head pose and mouth movement, OpenCV for identity.

These are the only parts of the feature that need the optional packages in
``requirements-vision.txt`` and the model files in
``VERIFICATION_MODELS_DIR``. They are imported lazily so the rest of the
service — and the unit tests — run without them.

Model licences (all allow commercial use):
- MediaPipe Face Landmarker: Apache-2.0 (Google model card).
- YuNet face detector: MIT (OpenCV Zoo).
- SFace face recogniser: Apache-2.0 (OpenCV Zoo). Its training-data provenance
  is still an open question upstream (opencv_zoo issue #313); see docs/DESIGN.md.
"""

import math
import os
from pathlib import Path
from typing import Any

from app.common.exceptions import VerificationUnavailableError
from app.config import Settings
from app.modules.verification.models import FrameObservation

# Largest image OpenCV may decode. Its own default (2^30 pixels) lets a
# 380 KB PNG expand to 1.2 GB; a profile or ID photo never needs more than
# this. Must be set before OpenCV first decodes an image.
MAX_IMAGE_PIXELS = 4096 * 4096
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_IMAGE_PIXELS))

# Faces are detected on images no larger than this on the long side.
_DETECT_MAX_SIDE = 1280

# A second face this confident and this large counts as another person.
_EXTRA_FACE_SCORE = 0.8
_EXTRA_FACE_MIN_PIXELS = 32


def model_paths(settings: Settings) -> dict[str, Path]:
    """Resolve the three model files from settings.

    Args:
        settings: Service settings.

    Returns:
        Paths keyed by ``landmarker``, ``detector`` and ``recognizer``.
    """
    base = Path(settings.VERIFICATION_MODELS_DIR)
    return {
        "landmarker": base / settings.VERIFICATION_FACE_LANDMARKER_MODEL,
        "detector": base / settings.VERIFICATION_FACE_DETECTOR_MODEL,
        "recognizer": base / settings.VERIFICATION_FACE_RECOGNIZER_MODEL,
    }


def check_vision_available(settings: Settings) -> None:
    """Fail fast, with a clear reason, when the vision stack cannot run.

    Args:
        settings: Service settings.

    Raises:
        VerificationUnavailableError: If a package or a model file is missing.
    """
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise VerificationUnavailableError(
            f"Video verification packages are not installed ({exc.name}). "
            "Install requirements-vision.txt."
        )
    missing = [p.name for p in model_paths(settings).values() if not p.is_file()]
    if missing:
        raise VerificationUnavailableError(
            "Video verification model files are missing: "
            + ", ".join(missing)
            + ". Run scripts/download_models.py."
        )


def vision_installed(settings: Settings) -> bool:
    """Whether the packages, model files and ffmpeg are all present, without importing anything.

    Cheap enough for the health endpoint, which must not load MediaPipe.

    Args:
        settings: Service settings.

    Returns:
        True when :func:`check_vision_available` would pass and ffmpeg is on PATH.
    """
    import importlib.util
    import shutil

    packages = all(importlib.util.find_spec(name) for name in ("cv2", "mediapipe", "numpy"))
    models = all(p.is_file() for p in model_paths(settings).values())
    return packages and models and shutil.which("ffmpeg") is not None


def yaw_pitch_from_matrix(matrix: Any, mirrored: bool) -> tuple[float, float]:
    """Head yaw and pitch, in degrees, from MediaPipe's face transformation matrix.

    MediaPipe's face geometry uses a camera space with x to the image's right
    and y up, and the canonical face looks along +z towards the camera. The
    face's forward direction is the matrix's third column. When the user turns
    to their own left, an unmirrored camera sees the nose move to the image's
    right, so a positive x component means "user's left". A mirrored recording
    reverses that.

    Args:
        matrix: 4x4 transformation matrix (nested sequences or a numpy array).
        mirrored: Whether the recording is the mirrored selfie preview.

    Returns:
        ``(yaw, pitch)``: yaw positive towards the user's left, pitch positive up.
    """
    fx, fy, fz = float(matrix[0][2]), float(matrix[1][2]), float(matrix[2][2])
    yaw = math.degrees(math.atan2(fx, fz))
    pitch = math.degrees(math.atan2(fy, math.hypot(fx, fz)))
    return (-yaw if mirrored else yaw), pitch


class FaceAnalyzer:  # pragma: no cover - exercised by the opt-in integration test
    """Per-frame head pose, mouth opening and face count with MediaPipe."""

    def __init__(self, settings: Settings):
        self._model = str(model_paths(settings)["landmarker"])
        self._mirrored = settings.VERIFICATION_MIRRORED_INPUT

    def analyze(self, frame_paths: list[str], frame_times: list[float]) -> list[FrameObservation]:
        """Measure every frame.

        Args:
            frame_paths: JPEG files, in time order.
            frame_times: Each frame's time in seconds.

        Returns:
            One observation per frame.
        """
        import cv2
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self._model),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        observations: list[FrameObservation] = []
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            for path, t in zip(frame_paths, frame_times, strict=True):
                bgr = cv2.imread(path)
                if bgr is None:
                    observations.append(FrameObservation(t=t, face_count=0))
                    continue
                h, w = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, int(round(t * 1000)))
                faces = result.face_landmarks or []
                if not faces:
                    observations.append(FrameObservation(t=t, face_count=0))
                    continue

                def area(lms: Any) -> float:
                    xs = [float(p.x) for p in lms]
                    ys = [float(p.y) for p in lms]
                    return (max(xs) - min(xs)) * (max(ys) - min(ys))

                main = max(range(len(faces)), key=lambda i: area(faces[i]))
                lms = faces[main]
                xs = [p.x * w for p in lms]
                ys = [p.y * h for p in lms]
                yaw = pitch = None
                if result.facial_transformation_matrixes:
                    yaw, pitch = yaw_pitch_from_matrix(
                        result.facial_transformation_matrixes[main], self._mirrored
                    )
                scores: dict[str, float] = {}
                if result.face_blendshapes:
                    scores = {c.category_name: c.score for c in result.face_blendshapes[main]}
                observations.append(
                    FrameObservation(
                        t=t,
                        face_count=len(faces),
                        yaw=yaw,
                        pitch=pitch,
                        jaw_open=scores.get("jawOpen"),
                        blink=max(
                            scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)
                        ),
                        box=(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)),
                    )
                )
        return observations


class FaceEmbedder:  # pragma: no cover - exercised by the opt-in integration test
    """Face embeddings with OpenCV's YuNet detector and SFace recogniser."""

    def __init__(self, settings: Settings):
        paths = model_paths(settings)
        self._detector_path = str(paths["detector"])
        self._recognizer_path = str(paths["recognizer"])
        self._detector: Any = None
        self._recognizer: Any = None

    def _load(self) -> None:
        import cv2

        if self._detector is None:
            self._detector = cv2.FaceDetectorYN.create(self._detector_path, "", (320, 320), 0.7)
            self._recognizer = cv2.FaceRecognizerSF.create(self._recognizer_path, "")

    def _detect(self, bgr: Any) -> tuple[Any, Any]:
        import cv2

        self._load()
        h, w = bgr.shape[:2]
        scale = _DETECT_MAX_SIDE / max(h, w)
        if scale < 1.0:
            bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(bgr)
        return bgr, faces

    def _embed(self, bgr: Any) -> list[float] | None:
        bgr, faces = self._detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        face = max(faces, key=lambda f: f[2] * f[3])
        aligned = self._recognizer.alignCrop(bgr, face)
        feature = self._recognizer.feature(aligned)
        return [float(v) for v in feature.flatten()]

    def embed_file(self, path: str) -> list[float] | None:
        """Embed the largest face in an image file, or None if there is no face."""
        import cv2

        bgr = cv2.imread(path)
        return None if bgr is None else self._embed(bgr)

    def count_faces(self, path: str) -> int:
        """Count clear faces in an image file.

        MediaPipe's landmarker misses a smaller second face (a person behind
        the user, a photo held beside them); YuNet finds it.
        """
        import cv2

        bgr = cv2.imread(path)
        if bgr is None:
            return 0
        _, faces = self._detect(bgr)
        if faces is None:
            return 0
        return sum(
            1
            for f in faces
            if f[14] >= _EXTRA_FACE_SCORE and min(f[2], f[3]) >= _EXTRA_FACE_MIN_PIXELS
        )

    def embed_bytes(self, data: bytes) -> list[float] | None:
        """Embed the largest face in encoded image bytes, or None if there is no face.

        Images above :data:`MAX_IMAGE_PIXELS` are refused by OpenCV and read
        as "no face", so a small file cannot expand into gigabytes.
        """
        import cv2
        import numpy as np

        try:
            bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            return None
        return None if bgr is None else self._embed(bgr)
