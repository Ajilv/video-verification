# User guide

This guide is for three readers:

- **[Integrators](#1-integrating-it)** adding video verification to an app;
- **[Operators](#2-running-it)** deploying and monitoring the service;
- **[Reviewers](#3-reviewing-attempts)** who check attempts sent to `review`.

[Section 4](#4-calibrating-the-thresholds) covers tuning, and
[section 5](#5-troubleshooting) common problems. The API reference is in the
[README](../README.md#api).

---

## 1. Integrating it

### The flow

```
Your app (browser/phone)        Your backend                 This service
────────────────────────        ────────────                 ────────────
user taps "Verify"      ──────▶ POST /sessions  ───────────▶ random challenge
                        ◀────── steps to show   ◀─────────── session_id, steps
show step 1, 2, 3 while
recording ONE video
upload the recording    ──────▶ POST /sessions/{id}/submit ▶ analysis (3–7 s)
                        ◀────── decision only   ◀─────────── decision, reasons, checks
```

Call this service **from your backend, not from the browser**:

- your backend knows who the user is and passes that as `subject_id`;
- the `X-API-Key` stays secret;
- your backend decides what to show the user. Forward `decision`, `reasons`
  and `retry_allowed`, never `checks[*].details`: the scores and thresholds in
  them would help someone tune an attack.

### Recording the video

| Do | Why |
|---|---|
| Record **one** continuous video covering every step | The order and timing of the moves are checked |
| Record the camera feed **un-mirrored** (the browser default, even when the preview is mirrored) | Otherwise left and right swap. If you must upload the mirrored preview, set `VERIFICATION_MIRRORED_INPUT=true` |
| Record **with audio**, from the same device | The digits are heard, and the mouth is matched to the voice |
| Keep it **3–30 seconds** (8–15 is typical) | Shorter or longer is rejected |
| Use **webm, mp4, mov or mkv**, up to 20 MB | Other formats are refused |
| Use at least 480p; 720p is plenty | Smaller faces are not detected reliably |

In a browser, `MediaRecorder` on a `getUserMedia({video: true, audio: true})`
stream produces a suitable webm (Chrome, Edge, Firefox) or mp4 (Safari).
`web/test_page.html` is a complete working example: create a session, show
the steps, record, submit.

### Showing the steps

Show `challenge.steps` one at a time. Each step has an English
`instruction`; translate it on the client for other languages. For example:

1. "Slowly turn your head to your right, then look back at the camera." (3 s)
2. "Slowly look up, then look back at the camera." (3 s)
3. "Look at the camera and read these digits out loud, one at a time: 4 - 7 - 2 - 9" (4–5 s)

Advance on a timer of about 3 seconds per head move. Leave the digits on
screen until the user finishes.

**Send `prompt_events`** with the upload: when each step appeared, in seconds
from the start of the recording, for example
`[{"step": 0, "shown_at": 0.8}, {"step": 1, "shown_at": 3.9}, {"step": 2, "shown_at": 7.0}]`.
Without them the timing checks are skipped (`prompt_timing` shows `skipped`).
With them, two more things are checked: reacting impossibly fast or slow, and
speaking before the digits were shown.

### What to tell your users

Show this before recording starts:

> - Find good, even light on your face, with no bright window behind you.
> - Hold the phone at eye level, with your whole face in the frame.
> - Make sure you are alone in the frame.
> - Turn your head clearly when asked, then look back at the camera.
> - Read the digits out loud, one at a time, in a normal voice.

Most `review` and `rejected` results from genuine users come from small head
turns, dim light, or speaking too quietly.

### Handling the result

| `decision` | What to do |
|---|---|
| `approved` | Continue. This means "passed automated checks", not proof of identity to KYC standards |
| `review` | Hold the action and queue the attempt for a person (see [section 3](#3-reviewing-attempts)), or ask the user to try again |
| `rejected` | Refuse. If `retry_allowed` is true, offer one more attempt with the tips above |

`retry_allowed` is false only for `face_mismatch` and `identity_changed`,
where recording again cannot help.

Map `reasons` to user-friendly hints, for example:

| Reason | Hint for the user |
|---|---|
| `challenge_not_followed` | "Turn your head further when asked, then look back at the camera." |
| `wrong_digits`, `speech_unclear` | "Read the digits clearly, one at a time." |
| `no_speech` | "We couldn't hear you. Check your microphone and speak up." |
| `face_not_visible`, `too_few_clear_frames` | "Keep your whole face in the frame, in good light." |
| `multiple_faces` | "Make sure you are alone in the frame." |
| `video_too_short`, `video_too_long` | "Record for 5 to 20 seconds." |

### Errors and limits

| Status | Meaning | What to do |
|---|---|---|
| 404 | Session unknown, expired (180 s) or already used | Start a new session |
| 409 | This exact file was already submitted | Record a new video |
| 413 | Upload too large | Lower the recording resolution or bitrate |
| 422 | The file isn't a readable video | Check the recorder's format |
| 429 | Too many attempts for this subject (default 5 per 15 minutes) | Wait for the `Retry-After` seconds |
| 503 | Feature off, a model missing, or too many open sessions | Check `/api/v1/health` |
| 504 | Analysis took too long | The same video may be sent again with a new session |

A wrong `subject_id` (403) does not use up the session, so a caller who only
knows the session id cannot spend the real user's attempt.

---

## 2. Running it

### One server

```bash
pip install -r requirements.txt -r requirements-vision.txt
python scripts/download_models.py
ENVIRONMENT=production API_KEY=<long random string> uvicorn app.main:app --host 0.0.0.0 --port 8000
```

or with Docker:

```bash
docker build -t video-verification .
docker run -p 8000:8000 -e ENVIRONMENT=production -e API_KEY=<secret> video-verification
```

Check `GET /api/v1/health`: `data.providers.video_verification` must be
`enabled`. `unavailable` means a vision package, a model file or ffmpeg is
missing; the logs say which.

**Sizing.** A 10-second clip takes about 4–7 s of CPU and 350 MB of memory.
`VERIFICATION_MAX_CONCURRENT` (default 2) caps analyses per process; extra
requests wait, up to `VERIFICATION_PROCESSING_TIMEOUT_SECONDS`. Allow about
one CPU core per concurrent analysis.

**Put a reverse proxy in front** (nginx, Caddy, a cloud load balancer) with
TLS and a request-size limit of about 30 MB. The service checks sizes
itself, but the upload is buffered to disk before it sees it.

### Several workers or servers

The default store keeps sessions in memory, so a session created on one
worker is unknown to another. To run more than one, point every worker at the
same Redis (6.2 or later) or Valkey:

```bash
VERIFICATION_REDIS_URL=redis://redis:6379/0 uvicorn app.main:app --workers 4 ...
```

Sessions, replay fingerprints and attempt counts then live in Redis, and keys
expire by themselves. Single use still holds: of two workers taking the same
session at once, only one gets it.

### Speech-to-text

| `STT_PROVIDER` | Cost | Privacy | Notes |
|---|---|---|---|
| `local` (default) | Free | Audio stays on the server | Downloads the Whisper model (~150 MB for `base`) on first use, into `WHISPER_MODEL_PATH`. Pre-download it for offline servers |
| `openai` | Paid per minute | Audio is sent to OpenAI | Needs `OPENAI_API_KEY` |

If speech-to-text cannot start, attempts are not rejected: the digit check
becomes a warning (`speech_recognition_unavailable`) and they go to review.
Watch the logs for "Speech-to-text unavailable".

### Monitoring

Prometheus can scrape `GET /metrics` (switch it off with
`METRICS_ENABLED=false`). It carries counts and timings only, never subjects
or session ids. It needs no API key, so expose it on your internal network
only.

| Metric | Type | Watch for |
|---|---|---|
| `verification_sessions_created_total` | counter | Traffic |
| `verification_decisions_total{decision}` | counter | A rising `review` or `rejected` share |
| `verification_reasons_total{reason}` | counter | Which check drives rejections |
| `verification_errors_total{status}` | counter | 429 spikes (someone retrying), 503s (overload or missing models), 504s |
| `verification_processing_seconds` | histogram | p95 approaching `VERIFICATION_PROCESSING_TIMEOUT_SECONDS` |

Suggested alerts:

- `review` + `rejected` above 30% for an hour;
- any 503 for 5 minutes;
- p95 processing time above 60 s.

### Privacy and data

- Uploaded media goes to a private temporary folder for the length of one
  call and is then deleted.
- Responses and logs never contain face embeddings, the transcript or the
  expected digits.
- With `STT_PROVIDER=openai` the voice is sent to OpenAI.
- **Review evidence** (below) is the one exception that keeps biometric
  data. It is off by default.

Face and voice recordings are biometric data in many jurisdictions (GDPR
Article 9, BIPA and others). Get consent, state how long anything is kept,
and restrict who can read logs and evidence.

---

## 3. Reviewing attempts

Set these to keep `review` attempts for a person to check:

```bash
VERIFICATION_EVIDENCE_DIR=/secure/evidence
VERIFICATION_EVIDENCE_DECISIONS=review          # or review,rejected
VERIFICATION_EVIDENCE_RETENTION_DAYS=7
```

Each kept attempt is a folder `<UTC time>_<session_id>/` with:

| File | Contents |
|---|---|
| `video.<ext>` | The recording |
| `reference.img` | The reference photo, if one was sent |
| `result.json` | Decision, reasons and every check's scores, plus `review`: the expected moves and digits, and what speech recognition heard |

The response says `"evidence_saved": true`. Folders older than the retention
period are deleted automatically. Restrict the directory to the reviewers'
accounts.

**Reviewing.** Open `result.json`, look at `reasons`, and watch the video for
those points:

| Reason | Look for |
|---|---|
| `speech_unclear` | Does the person say `review.expected_digits`? |
| `lip_sync_weak`, `audio_video_offset`, `mouth_moves_while_silent` | Do the lips match the voice? Is it a real face, not a photo, screen or mask? |
| `face_match_borderline` | Same person as `reference.img`? |
| `unusual_reaction_time`, `spoke_before_prompt` | Does it look like a live response to the steps, or a recording? |
| `audio_too_noisy_for_lip_sync` | Can you hear the digits over the noise, and do the lips move with them? |
| `speech_recognition_unavailable` | Speech-to-text was down: check the digits by ear |

---

## 4. Calibrating the thresholds

The default thresholds come from synthetic tests (rendered faces, synthetic
voices; see [DESIGN.md](DESIGN.md)). Real people and cameras differ, so check
them against real recordings before relying on the results.

1. Run in development with traces on:
   `ENVIRONMENT=development VERIFICATION_DEBUG_TRACES=true uvicorn app.main:app`
2. Open `http://localhost:8000/test`. Each attempt shows every check and plots
   head angles against the thresholds, and mouth opening against voice
   loudness. Download each recording from the page.
3. Collect at least 50 genuine attempts from different people, devices and
   rooms, and some attacks: a printed photo, a photo on a screen, a video of
   someone else, wrong digits.
4. For each threshold, compare the genuine and attack values in the traces.
   Set it with a safety margin on the genuine side.

| Setting | Default | Raise it if | Lower it if |
|---|---|---|---|
| `VERIFICATION_TURN_THRESHOLD_DEGREES` | 15 | Small involuntary moves count as turns | Genuine users fail `challenge_not_followed` |
| `VERIFICATION_PITCH_THRESHOLD_DEGREES` | 12 | Nodding while speaking counts as looking up | Genuine look-ups are missed |
| `VERIFICATION_LIPSYNC_MIN_CORRELATION` | 0.3 | Attacks reach `approved` | Genuine users get `lip_sync_weak` |
| `VERIFICATION_FACE_MATCH_THRESHOLD` | 0.363 | Different people match | The same person fails `face_mismatch` |
| `VERIFICATION_MIN_SPEECH_SECONDS` | 0.5 | Background noise counts as speech | Quick speakers get `no_speech` |

MediaPipe reads head turns at about 0.72× the true angle, so 15° measured is
about a 20° real turn.

---

## 5. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Health says `unavailable` | Vision package, model file or ffmpeg missing | Install `requirements-vision.txt`, run `scripts/download_models.py`, put ffmpeg on `PATH`. The 503 message names what is missing |
| Every attempt goes to review with `speech_recognition_unavailable` | Speech-to-text could not start | Check the logs. For `local`: is faster-whisper installed, and can it download or find the model? For `openai`: is `OPENAI_API_KEY` set? |
| Genuine users fail `challenge_not_followed` | Turns too small, or left and right swapped | Check the traces. If turns are in the wrong direction, the client uploads a mirrored video: set `VERIFICATION_MIRRORED_INPUT=true` |
| Genuine users get `speech_unclear` | Quiet microphone, strong accent, small Whisper model | Try `WHISPER_MODEL_SIZE=small`. Check the microphone level on the client |
| `face_not_visible` | Face too small, dark or cut off | Ask users to come closer, in better light. Record at least 480p |
| Sessions "not found" with several workers | In-memory store with several processes | Set `VERIFICATION_REDIS_URL` |
| 504 under load | Too many analyses at once for the CPUs | Add CPUs or servers; keep `VERIFICATION_MAX_CONCURRENT` at about one per core |
| 429 for a real user | Attempt limit reached | Wait `Retry-After` seconds, or raise `VERIFICATION_MAX_ATTEMPTS` |
| Service refuses to start: "API_KEY is not set" | Production without a key | Set `API_KEY`, or `ALLOW_NO_API_KEY=true` if your network restricts access |
