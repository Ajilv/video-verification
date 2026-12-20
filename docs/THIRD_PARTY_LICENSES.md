# Tools, models and licences

Everything this project uses, what for, and under which licence. Licences
were read from each package's own metadata (versions as pinned in the
requirements files), and from the model cards for the model files.

**Short version:** every component allows commercial use. Nothing paid is
needed unless you choose `STT_PROVIDER=openai`. The few copyleft items are
listed in [What to watch](#what-to-watch); none of them puts obligations on
this project's own code when used as described here.

This page is a summary, not legal advice. Each component's own licence text
is the authority.

## Runtime: Python packages (`requirements.txt`)

| Package | Version | Licence | Used for |
|---|---|---|---|
| fastapi | 0.141.1 | MIT | Web framework |
| starlette | 1.6.0 | BSD-3-Clause | ASGI toolkit under FastAPI |
| uvicorn | 0.38.0 | BSD-3-Clause | ASGI server |
| pydantic | 2.13.5 | MIT | Request/response models |
| pydantic-settings | 2.14.2 | MIT | Settings from environment / `.env` |
| python-multipart | 0.0.32 | Apache-2.0 | Multipart uploads |
| python-json-logger | 2.0.7 | BSD | JSON logs |
| faster-whisper | 1.2.1 | MIT | Local speech-to-text (default) |
| ctranslate2 | 4.9.4 | MIT | Inference engine under faster-whisper |
| av (PyAV) | 16.1.0 | BSD-3-Clause; its wheels bundle LGPL FFmpeg libraries | Audio decoding inside faster-whisper |
| onnxruntime | 1.32.0 | MIT | Voice-activity model inside faster-whisper |
| tokenizers | 0.23.3 | Apache-2.0 | Whisper tokenizer |
| huggingface-hub | 2.8.0 | Apache-2.0 | Downloads the Whisper model on first use |
| openai | 1.10.0 | Apache-2.0 | Only for `STT_PROVIDER=openai` |
| redis | 8.2.1 | MIT | Only when `VERIFICATION_REDIS_URL` is set |
| prometheus-client | 0.27.0 | Apache-2.0 AND BSD-2-Clause | `/metrics` |

## Runtime: vision packages (`requirements-vision.txt`)

| Package | Version | Licence | Used for |
|---|---|---|---|
| mediapipe | 1.4.0 | Apache-2.0 | Face landmarks: head pose, mouth opening |
| opencv-contrib-python | 5.1.0.95 | Apache-2.0 | YuNet face detection, SFace embeddings, image decoding |
| numpy | 2.5.5 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | Arrays for the vision packages |

## Models

Downloaded by `scripts/download_models.py` (face models, sha256-checked) or by
faster-whisper on first use (Whisper).

| Model | Licence | Source | Used for |
|---|---|---|---|
| MediaPipe Face Landmarker (`face_landmarker.task`) | Apache-2.0 | Google MediaPipe | Head yaw/pitch, `jawOpen` mouth opening |
| YuNet (`face_detection_yunet_2023mar.onnx`) | MIT | OpenCV Zoo | Face detection, second-face scan |
| SFace (`face_recognition_sface_2021dec.onnx`) | Apache-2.0 | OpenCV Zoo | Face embeddings for identity checks |
| Whisper `base` (CTranslate2 conversion) | MIT | OpenAI Whisper, converted by Systran | Spoken digits |

**SFace note:** the model file is published under Apache-2.0, but the
upstream discussion about the data it was trained on (opencv_zoo issue #313)
is unresolved. If that matters for your use, check it, or swap the embedder
behind the `Embedder` interface in `service.py`.

## System tools

| Tool | Licence | Used for |
|---|---|---|
| Python 3.12 | PSF License | Runtime |
| ffmpeg | LGPL-2.1+, or GPL-2.0+ for builds with GPL parts enabled (Debian's package is one) | Decoding uploaded videos. Run as a separate program, never linked into this code |
| Docker base image `python:3.12-slim` | Debian packages under their own licences; Python under PSF | Container image |

## Optional services

| Service | Licence | Notes |
|---|---|---|
| Redis server (for `VERIFICATION_REDIS_URL`) | Redis 7.4+: RSALv2 or SSPLv1; Redis 8+ also AGPLv3 | Talked to over the network, so its licence does not apply to this code. If you prefer a BSD server, [Valkey](https://valkey.io) (BSD-3-Clause) speaks the same protocol |
| Prometheus | Apache-2.0 | Scrapes `/metrics` |
| OpenAI API (`STT_PROVIDER=openai`) | Paid service under OpenAI's terms | Sends each attempt's audio to OpenAI |

## Development tools (`requirements-dev.txt`)

| Tool | Version | Licence | Used for |
|---|---|---|---|
| pytest | 7.4.4 | MIT | Tests |
| pytest-asyncio | 0.23.3 | Apache-2.0 | Async tests |
| pytest-cov | 4.1.0 | MIT | Coverage |
| httpx | 0.26.0 | BSD-3-Clause | Test client |
| fakeredis | 2.41.0 | BSD-3-Clause | Redis store tests without a server |
| ruff | 0.1.14 | MIT | Lint and format |
| mypy | 1.8.0 | MIT | Type checks |
| bandit | 1.7.7 | Apache-2.0 | Security scan |
| pip-audit | 2.10.1 | Apache-2.0 | Known-vulnerability scan |

CI runs on GitHub Actions (`actions/checkout`, `actions/setup-python`, both MIT).

## What to watch

- **ffmpeg.** Calling ffmpeg as a separate program does not make this code
  GPL or LGPL. Distributing it (for example in a published Docker image)
  means distributing ffmpeg's binaries, so keep its licence notice and make
  its source available as its licence requires; Debian's package already
  points to its source.
- **PyAV** wheels bundle LGPL FFmpeg libraries, loaded dynamically. Using
  them unmodified is fine for commercial use.
- **certifi** (MPL-2.0) and **tqdm** (MPL-2.0 AND MIT) come in indirectly,
  through the HTTP and download libraries. MPL is file-level copyleft: it
  only applies to changes made to those packages' own files.
- **Redis server** licence changed in 2024 (see above). It only matters if
  you offer Redis itself as a service; otherwise, or with Valkey, it does
  not.
- **Avoid adding** InsightFace, AdaFace or EdgeFace weights, Wav2Lip,
  AV-HuBERT, VocaLiST or DeepfakeBench: their weights are non-commercial.
  [docs/DESIGN.md](DESIGN.md) explains the alternatives that were researched.

All 94 packages in the development environment were scanned for GPL, LGPL,
AGPL, MPL and EUPL licences: certifi and tqdm, above, are the only matches.
