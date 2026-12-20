# Design: in-house video selfie verification

- **Status:** Phase 1
- **Date:** 2026-12-18

## Context

The goal is to check that a person recording a selfie video is live, present
and the person on file. That means three things: they follow a random
instruction (turn left, then right), they say a random phrase, and the face in
the video stays the same and matches a profile or ID photo.

The options researched fell into three groups:

1. **Paid identity vendors** (Onfido, Veriff, iProov, FaceTec, AWS Rekognition
   Face Liveness, Azure Face Liveness). These are the strongest against
   deepfakes and injected video, and they are certified (ISO 30107-3). They
   cost per check, send biometric data to a third party, and most require
   their own client SDK.
2. **Open-source building blocks.** These are free and self-hosted, but only a
   few have licences that allow commercial use. InsightFace, EdgeFace and
   AdaFace weights, the Oxford SyncNet and LatentSync weights, MMS forced
   alignment and Wav2Lip are all non-commercial or research-only.
3. **Complete open-source projects.** None is production-ready. Idswyft (MIT)
   is a Node reference with heuristic liveness, FacePlugin is proprietary, and
   2060-io is AGPL.

## Decision

Build phase 1 in-house from commercially licensed parts, behind a pluggable
spot for a certified presentation-attack detector later.

| Need | Component | Licence |
|---|---|---|
| Head pose, mouth opening, blinks | MediaPipe Face Landmarker (VIDEO mode) | Apache-2.0 |
| Face detection, embeddings | OpenCV YuNet + SFace | MIT / Apache-2.0 |
| Spoken digits | Whisper: faster-whisper locally (default) or the OpenAI API | MIT / paid API |
| Lip sync | Correlation of MediaPipe `jawOpen` with the audio loudness envelope | own code |
| Decoding | ffmpeg, called as a separate program | LGPL binary, not linked |

**Random challenge, single use.** `POST /sessions` draws 2 distinct head
movements and 4 digits (1–9, never the same digit twice in a row) from a CSPRNG and stores them in a session that
expires after 180 s. The first submit consumes the session whatever the
outcome. A replay check also rejects a video whose exact bytes were submitted
before. Digits are used instead of a sentence because number words are short,
easy to recognise in every supported language, and simple to match with a
one-slip tolerance.

**Digits are matched, not the whole transcript.** `digits.py` turns Whisper's
output into digits across English, Spanish, French, German, Italian,
Portuguese, Russian, Arabic and Hindi. It handles number words, Unicode
digits, "double five" and "forty-seven", and drops filler words. English
homophones ("to", "for") only count in English sessions, and Latin-script
words of other languages ("do" is Hindi for two) never leak into English.

**Lip sync without a model.** The Oxford SyncNet weights are not licensed for
commercial use. Instead the service correlates the mouth-opening signal with
the audio loudness envelope over the speech span, trying a small lag range.
A mouth that barely moves while speech is heard is a hard fail (photo, mask,
or a replayed voice), and so is one that moves no more while speaking than
while silent and does not follow the voice. Neither fails when the mouth
follows the voice at 0.5 or more. A weak correlation goes to review, because
good actors can fool a heuristic and honest people with beards or bad
lighting can score low.

**Three outcomes.** A failed check means `rejected`, any warning means
`review`, and otherwise the result is `approved`. Only checks with strong
evidence can fail: wrong movements, wrong digits, no speech, a mouth that
does not move with the voice (both lip-sync rules above), multiple faces, an
identity change mid-video, or a face mismatch. Soft signals warn instead:
reaction timing, weak or time-shifted lip sync, a borderline face match, or
speech recognition being unavailable. `retry_allowed` is false only for a
face mismatch or an identity change, where trying again cannot help.

**Privacy.** Raw media exists only in a temporary directory for the length of
one call. The response carries scores and reason codes, never embeddings, the
transcript or the expected digits. Logs carry the session id, the decision
and the reason codes only. The voice stays on the server with the default
`STT_PROVIDER=local`. With `STT_PROVIDER=openai` the audio track is sent to
OpenAI for transcription.

**Vision packages kept separate.** `mediapipe` and OpenCV go in
`requirements-vision.txt`, pinned to the calibrated versions. The Docker image
installs them and downloads the models. The health endpoint reports
`unavailable` when the packages, models or ffmpeg are missing. Vision imports
are lazy, so the unit tests run without them. The endpoints return 503 with a
specific reason when the feature is switched off (`VIDEO_VERIFICATION_ENABLED`)
or a package or model is missing.

## Consequences

**What phase 1 stops:** printed photos, photos on screens, static masks,
pre-recorded videos (the challenge is random and expires within minutes),
re-submitted videos, a second person in the frame, and a face swapped partway
through.

**What it does not stop:** real-time deepfakes and virtual-camera injection by
a determined attacker. These need a certified PAD vendor, and the
`presentation_attack` check is the place to add one. It reports `skipped`
until a provider is configured, so callers already handle the field. Until
then, treat `approved` as "passed automated checks", not as a KYC-grade
outcome.

**Calibration so far (2026-12-18), on synthetic but realistic inputs:**

- *Speech:* 85 Windows TTS digit codes in quiet, moderate and loud noise,
  through faster-whisper `base`. Before tuning, 36 of 40 matched, and the
  energy detector undercounted speech in noise. One threshold at 4× the
  floor kept 46% of speech, which would have rejected clear answers as
  `no_speech`. After tuning, 44 of 45 matched (100% in quiet and moderate
  noise) and speech was found in 45 of 45. The changes were: no zero and no
  repeated neighbours in challenges, "double 948" parsing, a two-threshold
  speech detector, and recognised session digits counting as speech.
- *Head pose:* a frontal photo rendered at known angles. MediaPipe's yaw
  reads about 0.72× the true angle, and the sign convention is confirmed.
  The turn threshold went from 20° to 15° measured (≈ 20° real). Look-up
  stays at 12° (≈ 15° real) so that nodding while speaking isn't counted.
- *Lip sync:* genuine speakers scored 0.78–0.87, a photo turned in front of
  the camera 0.26–0.32. The fixed mouth-movement floor wasn't enough, because
  head movement makes a photo's mouth reading jitter (0.017, above the 0.01
  floor). The decisive measure is mouth movement while speaking compared with
  while silent, on frontal frames: 1.82–4.64 for genuine speakers, 0.73–1.17
  for photos. A wide ±2 s offset search flags dubbed audio. A 1.6 s dub lined
  up at +1.7 s; genuine clips lined up at 0.
- *Known gap:* a voice dubbed with a short constant offset (about 0.8 s) on
  rhythmic counting still correlates at about 0.58 and is approved. Catching
  that needs a trained lip-sync model (licence-clean ones are scarce) or the
  PAD vendor.

**Internal review (2026-12-18).** Three independent reviews (security, decision
logic, deployment) and an adversarial video set found and fixed these, each
now covered by a regression test:

- *Honest users rejected:*
  - digits read with pauses scored as a still mouth;
  - a turn in the first second became the resting pose;
  - a face lost at the far point of a turn split it or erased it;
  - a look-up with a slight turn was missed;
  - filler words or repeating the code went past the one-slip tolerance;
  - common Arabic spellings didn't parse;
  - a cough before the prompt counted as answering early.
- *Attacks missed:*
  - a smaller second face in frame (MediaPipe found one face; a YuNet
    re-check now finds both);
  - a wrong `subject_id` burned the real user's session.
- *Abuse:*
  - the concurrency cap and timeout did not hold, because a timed-out thread
    kept running after its slot was freed;
  - uploads were read whole before the size check;
  - a 380 KB PNG decoded to 1.2 GB;
  - ffmpeg sniffed formats;
  - a disabled server built the STT provider and returned 502;
  - a full session store returned a bare 500.
- *Wiring:* speech-to-text must be built on its own. When it depended on
  unrelated credentials, a missing key silently dropped STT and every genuine
  user went to review (`speech_recognition_unavailable`).

On the adversarial set, these are handled correctly:

- *Still approved:* a dark room, 240p, heavy compression, 1080p at 60 fps,
  48 kHz stereo and a phone rotation tag.
- *Still rejected:* a frozen frame with a real voice, a face swapped
  halfway, a face leaving the frame, a photo with a voice, and too short or
  too long clips.

**Calibration on real recordings is still required before relying on the
thresholds.** The defaults are the turn threshold (15°), the look-up
threshold (12°), lip-sync correlation (0.3), the mouth-activity floor
(0.01), the speaking/silent ratio (1.5 with a 0.5 correlation bar), the
offset rule (≥ 0.4 s, +0.15 gain, ≥ 0.5 at the offset) and the SFace
threshold (0.363, OpenCV's published value). Rendered faces are idealised:
a real jaw does not follow loudness as closely as the rig's. Record real
attempts with the `/test` page (debug traces show every value),
collect a labelled set, and tune these.

**The yaw sign convention is confirmed on rendered faces, and still needs
checking on real devices.** Positive yaw
means the user turned to their own left in an un-mirrored recording, and this
is verified on still images. Browsers usually record the un-mirrored camera
feed even when the preview is mirrored. If a client uploads the mirrored
feed, set `VERIFICATION_MIRRORED_INPUT=true`.

**Memory or Redis.** Sessions, replay fingerprints and attempt counts are
held in memory by default (one worker), or in Redis when
`VERIFICATION_REDIS_URL` is set. Analysis runs in a thread under a semaphore
(`VERIFICATION_MAX_CONCURRENT`) with a timeout. A 10-second clip takes about
5 s on one CPU core: MediaPipe 56%, Whisper 23%, YuNet 10%, decoding 7%.

**SFace provenance.** OpenCV Zoo ships SFace under Apache-2.0, but the
upstream discussion of its training data (opencv_zoo #313) is unresolved.
Check this before commercial use, or swap the embedder behind
the `Embedder` protocol.

**Upload-based, not streaming.** The client records the whole attempt and
uploads it. A WebSocket flow that gives live guidance ("turn further") is a
later phase. `prompt_events` already lets the client report when each step was
shown, so the timing checks carry over.

## Hardening (2026-12-20)

Added after the first review, each with tests (`tests/test_improvements.py`):

- **Attempt limits.** At most `VERIFICATION_MAX_ATTEMPTS` sessions per subject
  in `VERIFICATION_ATTEMPT_WINDOW_SECONDS` (5 per 15 minutes), then 429 with
  `Retry-After`. Without this an attacker could request challenges without
  limit until one suited a prepared video, or probe the thresholds. Memory
  uses a sliding window; Redis a fixed window from the first attempt. A
  refused attempt is not counted, so waiting always works.
- **Redis store.** The same `SessionStore` interface on Redis 6.2+, so several
  workers share state. Single use comes from `GETDEL`: of two workers taking
  one session, only one gets it. The subject is compared before the delete,
  so a wrong `subject_id` still doesn't burn the real user's session. Every
  key carries its own expiry.
- **Quiet voices.** The copy of the audio sent to speech recognition is
  raised to a normal level (gain up to 20×, measured at the 99.9th percentile
  so one click can't block it). Speech detection and lip sync keep the
  original level, so the thresholds calibrated above are unchanged. When
  speech is present but no digit at all is recognised, the result is now
  `speech_unclear` (review), not `wrong_digits` (reject): that is a hearing
  failure, not a wrong answer. Hearing any wrong digit still rejects.
- **Urdu script.** Whisper sometimes writes Hindi speech in Urdu script. The
  Urdu number words are parsed for `hi` and the new `ur` language. Urdu
  letters are folded to their Arabic equivalents, and the folded Arabic and
  Urdu tables were checked to share no spelling with different values.
- **Review evidence.** Optional (`VERIFICATION_EVIDENCE_DIR`). For chosen
  decisions the video, reference photo and full result, with the expected
  digits and transcript that the API never returns, are written in a worker
  thread, folder mode 0700, and deleted after the retention period. A disk
  error is logged and never fails the request.
- **Metrics.** Prometheus counters and a histogram at `/metrics`, labelled
  only by decision, reason code and HTTP status, never by subject or session.
- **CI.** GitHub Actions: lint, format, types, bandit, tests with a 90%
  coverage floor, pip-audit, and a Docker build that must come up healthy.

## Future work

In rough order of value:

1. **A presentation-attack detector** (vendor or licence-clean model) in the
   `presentation_attack` check: the only real answer to real-time deepfakes
   and virtual cameras.
2. **Per-digit lip shapes.** Match mouth shapes to each spoken digit's
   timing, which would catch a puppet face or a dubbed voice with a short
   offset (the known gap above). Licence-clean trained models are scarce
   (LatentSync's StableSyncNet is openrail++, needs legal review).
3. **Calibration on real recordings**, as above.
4. **Speed:** reuse one landmarker per worker (saves 0.3–0.4 s per video),
   decode with PyAV instead of an ffmpeg process.
5. **Neural voice detection** (silero-vad, MIT) in place of the energy
   detector. More robust in noise, but every speech threshold would need
   recalibrating.
6. **Live guidance** over WebSocket.

Deliberately not done: giving Whisper the expected digits as a hint. It
would improve recognition, but would also bias it toward hearing the right
answer, weakening the check.
