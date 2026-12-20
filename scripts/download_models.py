"""Download the video-verification models and check their checksums.

Usage:
    python scripts/download_models.py [--dest ./models/verification]

The destination defaults to VERIFICATION_MODELS_DIR, or ./models/verification.
A file that is already present with the right checksum is not downloaded again.
A checksum mismatch is a hard failure: a model swapped upstream must be
reviewed, not silently picked up.

Licences (all allow commercial use):
    face_landmarker.task                 Apache-2.0  Google MediaPipe
    face_detection_yunet_2023mar.onnx    MIT         OpenCV Zoo
    face_recognition_sface_2021dec.onnx  Apache-2.0  OpenCV Zoo
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}


def sha256(path: Path) -> str:
    """Return the file's SHA-256 hex digest."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Download any missing model and verify every checksum."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dest",
        default=os.environ.get("VERIFICATION_MODELS_DIR", "./models/verification"),
        help="Folder to store the models in",
    )
    args = parser.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    for name, (url, expected) in MODELS.items():
        target = dest / name
        if target.is_file() and sha256(target) == expected:
            print(f"ok       {name}")
            continue
        print(f"download {name}")
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, partial)  # noqa: S310 - fixed https URLs above
        actual = sha256(partial)
        if actual != expected:
            partial.unlink()
            print(
                f"CHECKSUM MISMATCH for {name}: expected {expected}, got {actual}", file=sys.stderr
            )
            return 1
        partial.replace(target)
        print(f"ok       {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
