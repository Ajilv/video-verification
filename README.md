# Video Verification

By [Ajil Sajith](https://github.com/Ajilv)

A self-hosted FastAPI service that checks a selfie video is a **live person**,
following a **random challenge**, and optionally **the same person as a
reference photo**.

The user turns their head in a random order and reads out random digits. The
service checks that:

- the head moves match the challenge;
- the spoken digits match (speech-to-text in 10 languages);
- the mouth moves with the voice (lip sync);
- the face stays the same person and matches the reference photo;
- only one face is in frame.

The result is `approved`, `review` or `rejected`, with reason codes.

Everything runs on your own server with free, commercially licensed
components: MediaPipe, OpenCV YuNet and SFace, Whisper and ffmpeg. No paid API
is needed.

> **Phase 1 limits.** It stops printed photos, photos on screens, static masks,
> pre-recorded and replayed videos, a second person in frame, and a face
> swapped partway through. It does **not** stop real-time deepfakes or
> virtual-camera injection; that needs a certified presentation-attack
> detector (the `presentation_attack` check is the place to plug one in).
> Treat `approved` as "passed automated checks", not as KYC-grade proof.

**Documentation:** [User guide](docs/USER_GUIDE.md) (integrating, running,
reviewing, calibrating, troubleshooting) ·
[Tools and licences](docs/THIRD_PARTY_LICENSES.md) ·
[Design](docs/DESIGN.md)

## How it works

```
Client / your backend                         This service
─────────────────────                         ────────────
POST /api/v1/verification/sessions  ───────▶  random challenge, e.g.
                                              turn right → look up → say "4 7 2 9"
                                    ◀───────  session_id, steps, expires_at (180 s)

record one video following the steps

POST /sessions/{id}/submit          ───────▶  ffmpeg → 10 fps frames + 16 kHz audio
  video, reference photo (optional)           MediaPipe: head yaw/pitch, mouth opening
                                              YuNet + SFace: faces, identity
                                              Whisper: spoken digits
                                              signals: moves, lip sync, timing
                                    ◀───────  decision, reasons, per-check results
```

The design, the reasoning behind each threshold, and how they were calibrated
are in [docs/DESIGN.md](docs/DESIGN.md).

## Quick start

Requirements: Python 3.12 and ffmpeg on `PATH`.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt -r requirements-vision.txt
python scripts/download_models.py    # ~40 MB of face models, sha256-checked
cp .env.example .env
uvicorn app.main:app --port 8000
```

Then open <http://localhost:8000/test>: a browser page that creates a session,
walks you through the challenge with your camera, submits the recording and
shows every check. It is served in development only. Add
`VERIFICATION_DEBUG_TRACES=true` to `.env` to see per-frame head angles and
mouth vs. voice plots, which is what calibrating the thresholds needs.

The first transcription downloads the Whisper model (`base`, about 150 MB) into
`WHISPER_MODEL_PATH`.

### Docker

```bash
docker build -t video-verification .
docker run -p 8000:8000 -e ENVIRONMENT=production -e API_KEY=change-me video-verification
```

The image includes ffmpeg, the vision packages and the face models.

## API

All endpoints except health need an `X-API-Key` header when `API_KEY` is set.
Every response uses the envelope `{"status": bool, "message": str, "data": ...}`.

### `POST /api/v1/verification/sessions`

```json
{ "subject_id": "user-123", "language": "en" }
```

Response `data`:

```json
{
  "session_id": "kQ8yMQ1dst76Peyb1st-IeyUq8kXKN_P",
  "subject_id": "user-123",
  "language": "en",
  "expires_at": "2026-12-20T10:03:00Z",
  "challenge": {
    "actions": ["turn_right", "look_up"],
    "digits": "4729",
    "steps": [
      { "type": "head_action", "action": "turn_right", "instruction": "Slowly turn your head to your right, then look back at the camera." },
      { "type": "head_action", "action": "look_up", "instruction": "Slowly look up, then look back at the camera." },
      { "type": "speak_digits", "digits": "4729",
        "instruction": "Look at the camera and read these digits out loud, one at a time: 4 - 7 - 2 - 9" }
    ]
  }
}
```

### `POST /api/v1/verification/sessions/{session_id}/submit`

Multipart form:

| Field | Required | Notes |
|---|---|---|
| `subject_id` | yes | Must match the session |
| `video` | yes | `webm`, `mp4`, `mov` or `mkv`, 3–30 s, up to 20 MB |
| `reference_image` | no | Profile or ID photo (JPEG/PNG, up to 5 MB). Without it, `reference_match` is skipped |
| `prompt_events` | no | JSON `[{"step": 0, "shown_at": 1.2}, ...]`: seconds from recording start when each step was shown. Enables the timing checks |

Response `data`:

```json
{
  "session_id": "kQ8yMQ1dst76Peyb1st-IeyUq8kXKN_P",
  "subject_id": "user-123",
  "decision": "approved",
  "reasons": [],
  "checks": {
    "media":                { "status": "passed",  "reason": null, "details": {} },
    "face_presence":        { "status": "passed",  "reason": null, "details": {} },
    "head_movements":       { "status": "passed",  "reason": null, "details": {} },
    "prompt_timing":        { "status": "passed",  "reason": null, "details": {} },
    "speech":               { "status": "passed",  "reason": null, "details": {} },
    "spoken_digits":        { "status": "passed",  "reason": null, "details": {} },
    "lip_sync":             { "status": "passed",  "reason": null, "details": {} },
    "identity_consistency": { "status": "passed",  "reason": null, "details": {} },
    "reference_match":      { "status": "passed",  "reason": null, "details": {} },
    "presentation_attack":  { "status": "skipped", "reason": "pad_provider_not_configured", "details": {} }
  },
  "retry_allowed": true,
  "processing_ms": 3450,
  "evidence_saved": false
}
```

`evidence_saved` is true when the attempt was kept for review (see
[Review evidence](docs/USER_GUIDE.md#3-reviewing-attempts)).
`details` holds scores and thresholds. Forward only `decision`, `reasons` and
`retry_allowed` to end users: the details would help someone tune an attack.

### Decision rules

- Any **failed** check → `rejected`; any **warning** → `review`; otherwise `approved`.
- **Reject** (strong evidence): `challenge_not_followed`, `wrong_digits`,
  `no_speech`, `mouth_not_moving`, `multiple_faces`, `face_not_visible`,
  `identity_changed`, `face_mismatch`, `video_too_short`, `video_too_long`.
- **Review** (soft signals): `lip_sync_weak`, `audio_video_offset`,
  `mouth_moves_while_silent`, `audio_too_noisy_for_lip_sync`,
  `unusual_reaction_time`, `spoke_before_prompt`, `face_match_borderline`,
  `reference_photo_unusable`, `too_few_clear_frames`,
  `speech_recognition_unavailable`, `speech_unclear` (speech was heard but no
  digit was recognised, usually a quiet or muffled voice).
- `retry_allowed` is false only for `face_mismatch` and `identity_changed`.

### Errors

| Status | When |
|---|---|
| 400 | Unsupported language or file type, bad `prompt_events` |
| 401 | Missing or wrong `X-API-Key` |
| 403 | `subject_id` doesn't match the session (the session is not used up) |
| 404 | Session unknown, expired or already used |
| 409 | The exact same video was submitted before |
| 413 | Video or reference image too large |
| 422 | The video can't be decoded or has no picture |
| 429 | Too many sessions for this `subject_id` (`VERIFICATION_MAX_ATTEMPTS` per `VERIFICATION_ATTEMPT_WINDOW_SECONDS`); see the `Retry-After` header |
| 503 | Verification switched off, packages or models missing, or too many open sessions |
| 504 | Processing took longer than `VERIFICATION_PROCESSING_TIMEOUT_SECONDS` |

### `GET /api/v1/health`

No key needed. `data.providers.video_verification` is `enabled`, `disabled`,
or `unavailable` (switched on, but packages, models or ffmpeg are missing).

### `GET /metrics`

Prometheus metrics: sessions, decisions, reason codes, refused requests and
processing time. No personal data. Off with `METRICS_ENABLED=false`; expose it
on an internal network only.

## Configuration

Every setting is in [.env.example](.env.example) with its default. The main ones:

| Variable | Default | Notes |
|---|---|---|
| `API_KEY` | empty | Required outside development (or set `ALLOW_NO_API_KEY=true`) |
| `STT_PROVIDER` | `local` | `local` = faster-whisper on this machine (free, audio stays here); `openai` = OpenAI Whisper API (paid) |
| `WHISPER_MODEL_SIZE` | `base` | Larger models are more accurate and slower |
| `VERIFICATION_ACTION_COUNT` / `VERIFICATION_DIGIT_COUNT` | `2` / `4` | Challenge size |
| `VERIFICATION_LANGUAGES` | `en,ar,hi,ur,es,fr,de,it,pt,ru` | Languages for the spoken digits. Hindi also accepts digits Whisper writes in Urdu script |
| `VERIFICATION_TURN_THRESHOLD_DEGREES` / `..._PITCH_...` | `15` / `12` | Measured degrees; MediaPipe reads about 0.72× the true angle |
| `VERIFICATION_FACE_MATCH_THRESHOLD` | `0.363` | SFace cosine similarity (OpenCV's published value) |
| `VERIFICATION_MIRRORED_INPUT` | `false` | Set `true` if the client uploads the mirrored selfie preview |
| `VERIFICATION_MAX_CONCURRENT` | `2` | Analyses running at once, per process |
| `VERIFICATION_MAX_ATTEMPTS` / `VERIFICATION_ATTEMPT_WINDOW_SECONDS` | `5` / `900` | Sessions allowed per subject in the window, then 429 |
| `VERIFICATION_REDIS_URL` | empty | Redis 6.2+ (or Valkey) shared by every worker. Empty = in memory, one worker |
| `VERIFICATION_EVIDENCE_DIR` | empty | Keep attempts for human review here (off when empty) |
| `VERIFICATION_EVIDENCE_DECISIONS` / `..._RETENTION_DAYS` | `review` / `7` | Which decisions to keep, and for how long |
| `METRICS_ENABLED` | `true` | Serve `/metrics` |

The thresholds are starting values from synthetic calibration. **Check them
against real recordings** (the `/test` page can download each attempt) before
relying on them.

## Development

```bash
pip install -r requirements-dev.txt
pytest                       # unit tests, no models or Redis needed
ruff check . && ruff format --check .
mypy app/
bandit -c pyproject.toml -r app
pip-audit -r requirements.txt -r requirements-vision.txt
```

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs all
of these, plus a Docker build and health check, on every push and pull request.

The unit tests use synthetic per-frame measurements and audio
(`tests/verification_helpers.py`) with fake vision and speech components, and
fakeredis for the Redis store.
The integration test runs the real ffmpeg, MediaPipe and OpenCV models on a
clip built from a face photo. Use a photo with the head turned 10–20° to one
side:

```bash
VERIFICATION_TEST_MODELS_DIR=./models/verification \
VERIFICATION_TEST_FACE_IMAGE=/path/to/face.jpg \
pytest tests/test_verification_integration.py --run-integration
```

## Project layout

```
app/
├── main.py                     FastAPI app, error handling, health, /test page
├── config/settings.py          All settings (environment / .env)
├── common/                     Errors, response envelope, logging, API key, metrics
└── modules/
    ├── speech/                 Speech-to-text: local faster-whisper or OpenAI
    └── verification/
        ├── router.py           HTTP endpoints
        ├── service.py          Sessions, analysis pipeline, checks
        ├── challenge.py        Random head moves + digits
        ├── store.py            Sessions, replay fingerprints, attempt limits (memory or Redis)
        ├── evidence.py         Optional evidence for human review
        ├── media.py            ffmpeg decoding to frames + audio
        ├── vision.py           MediaPipe / OpenCV adapters
        ├── signals.py          Head moves, speech, lip sync, identity
        ├── digits.py           Transcript → digits in 10 languages
        └── decision.py         Checks → approved / review / rejected
scripts/download_models.py      Downloads and verifies the face models
web/test_page.html              Browser tester (served at /test in development)
docs/USER_GUIDE.md              Integrating, running, reviewing, calibrating
docs/THIRD_PARTY_LICENSES.md    Every tool, package and model with its licence
docs/DESIGN.md                  Design, calibration, known gaps
.github/workflows/ci.yml        Lint, types, security, tests, audit, Docker
CONTRIBUTING.md                 How to contribute
CLAUDE.md                       Guidance for AI coding assistants
```

## Production notes

- **One worker, or Redis.** By default sessions, replay fingerprints and
  attempt counts live in memory. For several workers or servers set
  `VERIFICATION_REDIS_URL`.
- **Put a request-size limit on your proxy.** Uploads are checked in 1 MB
  chunks, but the multipart body is spooled to disk before the app sees it.
- **Biometric data.** Media is kept only in a temporary directory for the
  length of one call. Responses and logs never contain embeddings, the
  transcript or the expected digits. With `STT_PROVIDER=openai` the voice is
  sent to OpenAI. Review evidence, when switched on, is the one thing kept on
  disk; it expires after `VERIFICATION_EVIDENCE_RETENTION_DAYS`.

## Third-party components

| Component | Used for | Licence |
|---|---|---|
| MediaPipe Face Landmarker | Head pose, mouth opening | Apache-2.0 |
| OpenCV YuNet | Face detection | MIT |
| OpenCV SFace | Face embeddings | Apache-2.0 (training-data provenance is an open upstream question, opencv_zoo #313) |
| faster-whisper | Local speech-to-text | MIT |
| ffmpeg | Decoding, run as a separate program | LGPL (GPL in some builds) |
| redis-py, prometheus-client | Shared store, metrics | MIT; Apache-2.0 AND BSD-2-Clause |

All are free for commercial use. The full list, with versions, models, dev
tools and what to watch, is in [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md).

## Contributing

Issues and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Author

Designed and built by [Ajil Sajith](https://github.com/Ajilv).

## License

[MIT](LICENSE) © 2026 Ajil Sajith. The third-party components above keep their
own licences.
