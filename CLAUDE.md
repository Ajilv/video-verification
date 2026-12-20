# CLAUDE.md

Guidance for Claude (and other AI coding assistants) working in this repo.
Human contributors: see [CONTRIBUTING.md](CONTRIBUTING.md).

## What this is

A self-hosted FastAPI service that verifies a selfie video: random challenge
(head turns + spoken digits), head pose, speech-to-text, lip sync, face match.
Result: `approved` / `review` / `rejected` with reason codes.
Start with [README.md](README.md), then [docs/DESIGN.md](docs/DESIGN.md) for
why things are the way they are.

## Commands

```bash
pip install -r requirements-dev.txt          # add requirements-vision.txt to run the real pipeline
pytest                                        # unit tests, no models, no Redis
ruff check . && ruff format --check .
mypy app/
bandit -c pyproject.toml -r app
pip-audit -r requirements.txt -r requirements-vision.txt
```

Integration test (real ffmpeg, MediaPipe, OpenCV; needs models and a face photo
with the head turned 10–20°):

```bash
python scripts/download_models.py
VERIFICATION_TEST_MODELS_DIR=./models/verification VERIFICATION_TEST_FACE_IMAGE=face.jpg \
  pytest tests/test_verification_integration.py --run-integration
```

Run locally: `ENVIRONMENT=development python -m app.main`, tester at
`http://localhost:8000/test`. CI (`.github/workflows/ci.yml`) runs all checks
with a 90% coverage floor.

## Layout

- `app/modules/verification/`: `router.py` (HTTP) → `service.py` (pipeline,
  `build_checks`) → `signals.py` (pure measurements), `decision.py` (checks →
  decision), `digits.py`, `challenge.py`, `store.py` (memory/Redis),
  `media.py` (ffmpeg), `vision.py` (MediaPipe/OpenCV), `evidence.py`.
- `app/modules/speech/`: STT providers; `build_stt_provider` picks one.
- `app/common/`: errors, response envelope, logging, API key, metrics.
- `app/config/settings.py`: every setting. Each one is also in `.env.example`.

## Rules

- **Every change comes with tests.** Signal and decision logic is tested with
  synthetic frames and audio (`tests/verification_helpers.py`); keep it that
  way, no real media in unit tests.
- **Never log or return biometric data**: no embeddings, transcripts, expected
  digits or media in responses or logs. Only `evidence.py` writes media, and
  only when configured.
- **Errors** are `ServiceError` subclasses in `app/common/exceptions.py`;
  responses use the `{"status", "message", "data"}` envelope.
- **New setting** → add to `Settings` with `Field` bounds, to `.env.example`,
  and to the README table if users will change it.
- **Thresholds** come from calibration (DESIGN.md). Don't change one without
  data, and record the evidence in DESIGN.md.
- **New dependency** → pin it, check its licence and add it to
  `docs/THIRD_PARTY_LICENSES.md`. Weights must allow commercial use; the
  "avoid" list there is deliberate.
- Docstrings on public functions (Google style); type hints everywhere
  (`mypy` must pass).
- Never commit models, media, `.env` or `evidence/` (all in `.gitignore`).
