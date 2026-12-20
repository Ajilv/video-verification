"""Video verification: issue a random challenge, then check a recorded attempt.

Flow:
1. ``create_session`` draws a random head-movement order and random digits and
   stores them in a single-use session with a short expiry.
2. The client records the user following the steps and the caller submits it.
3. ``verify`` decodes the video, measures every frame, transcribes the audio
   and runs each check. Raw media lives only in a temporary directory for the
   length of the call.
"""

import asyncio
import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from app.common import metrics
from app.common.exceptions import (
    InvalidVerificationMediaError,
    UnsupportedLanguageError,
    VerificationRateLimitedError,
    VerificationReplayError,
    VerificationSessionNotFoundError,
    VerificationSubjectMismatchError,
    VerificationUnavailableError,
)
from app.common.logger import get_logger
from app.config import Settings
from app.modules.speech.providers.base import STTProvider
from app.modules.verification import signals
from app.modules.verification.challenge import challenge_steps, generate_challenge
from app.modules.verification.decision import decide
from app.modules.verification.digits import digits_match, extract_digits
from app.modules.verification.evidence import EvidenceStore
from app.modules.verification.media import decode_media, normalize_wav
from app.modules.verification.models import (
    ChallengeResponse,
    CheckResult,
    CheckStatus,
    FrameObservation,
    PromptEvent,
    SessionResponse,
    VerificationResult,
    VerificationSession,
)
from app.modules.verification.store import InMemorySessionStore, SessionStore

logger = get_logger(__name__)

# How long a submitted video's fingerprint is remembered to block resubmission.
_REPLAY_MEMORY_SECONDS = 7 * 24 * 3600
# Mouth movement (std of MediaPipe jawOpen while speaking) below this is a still mouth.
_MIN_MOUTH_ACTIVITY = 0.01
# Mouth movement while speaking must exceed movement while silent by this factor
# (29 rendered videos: genuine speakers 1.82-4.64, photos with a turning head
# 0.73-1.17; 1.5 sits between them).
_MOUTH_SPEECH_RATIO = 1.5
# Below that ratio, a mouth that follows the voice less than this is a photo.
_PHOTO_MAX_CORRELATION = 0.5
# Voice/mouth alignment this far from zero, and this much better than near zero,
# means the audio was shifted (a 1.6 s dub measured 1.7 s / +0.32; genuine 0 / 0).
_OFFSET_SECONDS = 0.4
_OFFSET_GAIN = 0.15
# ...and the voice must follow the mouth strongly at that shift. A photo's
# random jitter found a chance "best" shift of -1.2 s at only 0.27; the real
# dub lined up at 0.73.
_OFFSET_MIN_CORRELATION = 0.5
# Head within this many degrees of its resting pose counts as facing the camera.
_FRONTAL_DEGREES = 8.0
# A borderline face match goes to review instead of passing.
_FACE_MATCH_MARGIN = 0.05
# Every Nth frame with a face is re-checked by a second detector for another
# face; more than this share of them with a second face is "multiple_faces".
_FACE_SCAN_STRIDE = 3
# Share of the detected speech that must come before the "read the digits"
# prompt for the answer to count as given early.
_EARLY_SPEECH_SHARE = 0.5
_EXTRA_FACE_SHARE = 0.2


class Analyzer(Protocol):
    """Measures faces in frames (``vision.FaceAnalyzer``)."""

    def analyze(self, frame_paths: list[str], frame_times: list[float]) -> list[FrameObservation]:
        """Return one observation per frame."""
        ...


class Embedder(Protocol):
    """Produces face embeddings (``vision.FaceEmbedder``)."""

    def embed_file(self, path: str) -> list[float] | None:
        """Embed the largest face in an image file."""
        ...

    def embed_bytes(self, data: bytes) -> list[float] | None:
        """Embed the largest face in encoded image bytes."""
        ...

    def count_faces(self, path: str) -> int:
        """Count clear faces in an image file."""
        ...


@dataclass
class Measurements:
    """Everything measured from one video, before any rule is applied."""

    duration: float
    frame_times: list[float]
    observations: list[FrameObservation]
    audio_samples: list[float]
    audio_rate: int
    wav_bytes: bytes
    embeddings: list[list[float]] = field(default_factory=list)
    reference_embedding: list[float] | None = None
    reference_given: bool = False
    base_yaw: float = 0.0
    base_pitch: float = 0.0
    truncated: bool = False
    # Second-opinion face count on a sample of frames (see _measure).
    scanned_frames: int = 0
    extra_face_frames: int = 0


def _discard_result(task: "asyncio.Future[Any]") -> None:
    """Retrieve an abandoned task's outcome so it is not logged as never retrieved."""
    if not task.cancelled():
        task.exception()


def _default_analyzer(settings: Settings) -> Analyzer:  # pragma: no cover - needs vision deps
    from app.modules.verification.vision import FaceAnalyzer

    return FaceAnalyzer(settings)


def _default_embedder(settings: Settings) -> Embedder:  # pragma: no cover - needs vision deps
    from app.modules.verification.vision import FaceEmbedder

    return FaceEmbedder(settings)


def _default_vision_check(settings: Settings) -> None:  # pragma: no cover - needs vision deps
    from app.modules.verification.vision import check_vision_available

    check_vision_available(settings)


class VerificationService:
    """Issues challenges and verifies recorded attempts."""

    def __init__(
        self,
        settings: Settings,
        stt_provider: STTProvider | None = None,
        store: SessionStore | None = None,
        analyzer_factory: Callable[[Settings], Analyzer] = _default_analyzer,
        embedder_factory: Callable[[Settings], Embedder] = _default_embedder,
        vision_check: Callable[[Settings], None] = _default_vision_check,
        media_decoder: Callable[..., Any] = decode_media,
        evidence: EvidenceStore | None = None,
    ):
        self.settings = settings
        self._stt = stt_provider
        self._store: SessionStore = store or InMemorySessionStore()
        self._analyzer_factory = analyzer_factory
        self._embedder_factory = embedder_factory
        self._vision_check = vision_check
        self._decode = media_decoder
        if evidence is None and settings.VERIFICATION_EVIDENCE_DIR:
            evidence = EvidenceStore(
                settings.VERIFICATION_EVIDENCE_DIR,
                settings.verification_evidence_decisions_list,
                settings.VERIFICATION_EVIDENCE_RETENTION_DAYS,
            )
        self._evidence = evidence
        self._vision_ready = False
        self._semaphore = asyncio.Semaphore(max(1, settings.VERIFICATION_MAX_CONCURRENT))

    # ------------------------------------------------------------------
    # Availability and validation
    # ------------------------------------------------------------------

    def ensure_available(self) -> None:
        """Raise unless the feature is switched on and its dependencies load.

        Raises:
            VerificationUnavailableError: When disabled or missing a dependency.
        """
        if not self.settings.VIDEO_VERIFICATION_ENABLED:
            raise VerificationUnavailableError(
                "Video verification is switched off on this server (VIDEO_VERIFICATION_ENABLED)."
            )
        if not self._vision_ready:
            self._vision_check(self.settings)
            self._vision_ready = True

    def _normalize_language(self, language: str) -> str:
        code = language.strip().replace("_", "-").split("-")[0].lower()
        allowed = self.settings.verification_languages_list
        if code not in allowed:
            raise UnsupportedLanguageError(code, allowed)
        return code

    def video_format(self, filename: str) -> str:
        """Return the container format named by a filename, if it is supported.

        Args:
            filename: The uploaded file's name.

        Returns:
            The lower-case extension.

        Raises:
            InvalidVerificationMediaError: If the format is not supported.
        """
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        allowed = self.settings.verification_video_formats_list
        if ext not in allowed:
            raise InvalidVerificationMediaError(
                f"Video format '{ext or 'unknown'}' is not supported. Supported formats: {', '.join(allowed)}"
            )
        return ext

    def _validate_video(self, video: bytes, filename: str) -> str:
        ext = self.video_format(filename)
        if not video:
            raise InvalidVerificationMediaError("The video file is empty.")
        limit = self.settings.VERIFICATION_MAX_VIDEO_SIZE_MB * 1024 * 1024
        if len(video) > limit:
            raise InvalidVerificationMediaError(
                f"The video is larger than {self.settings.VERIFICATION_MAX_VIDEO_SIZE_MB}MB.",
                status_code=413,
            )
        return ext

    def _validate_reference(self, reference: bytes | None) -> None:
        if reference is None:
            return
        if not reference:
            raise InvalidVerificationMediaError("The reference image is empty.")
        limit = self.settings.VERIFICATION_MAX_IMAGE_SIZE_MB * 1024 * 1024
        if len(reference) > limit:
            raise InvalidVerificationMediaError(
                f"The reference image is larger than {self.settings.VERIFICATION_MAX_IMAGE_SIZE_MB}MB.",
                status_code=413,
            )

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(self, subject_id: str, language: str) -> SessionResponse:
        """Issue a new single-use session with a random challenge.

        Args:
            subject_id: The caller's id for the person being verified.
            language: Language the digits will be spoken in.

        Returns:
            The session and the steps the client must show.
        """
        self.ensure_available()
        lang = self._normalize_language(language)
        retry_after = self._store.record_attempt(
            subject_id,
            self.settings.VERIFICATION_MAX_ATTEMPTS,
            self.settings.VERIFICATION_ATTEMPT_WINDOW_SECONDS,
        )
        if retry_after:
            logger.warning("Verification attempt limit reached", extra={"retry_after": retry_after})
            raise VerificationRateLimitedError(retry_after)
        challenge = generate_challenge(
            self.settings.VERIFICATION_ACTION_COUNT, self.settings.VERIFICATION_DIGIT_COUNT
        )
        session = self._store.create(
            subject_id, lang, challenge, self.settings.VERIFICATION_SESSION_TTL_SECONDS
        )
        metrics.session_created()
        logger.info(
            "Verification session created",
            extra={"session_id": session.session_id, "language": lang},
        )
        return SessionResponse(
            session_id=session.session_id,
            subject_id=subject_id,
            language=lang,
            expires_at=datetime.fromtimestamp(session.expires_at, tz=UTC),
            challenge=ChallengeResponse(
                actions=challenge.actions,
                digits=challenge.digits,
                steps=challenge_steps(challenge),
            ),
        )

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    async def verify(
        self,
        session_id: str,
        subject_id: str,
        video: bytes,
        filename: str,
        reference_image: bytes | None = None,
        prompt_events: list[PromptEvent] | None = None,
    ) -> VerificationResult:
        """Check a recorded attempt against its session's challenge.

        Cheap validation runs first so a malformed upload does not burn the
        session. After that the session is consumed: whatever the outcome, the
        same challenge can never be answered twice.

        Args:
            session_id: The session being answered.
            subject_id: Must match the session's subject.
            video: The recorded video bytes.
            filename: Original filename, used for the container format.
            reference_image: Optional profile or ID photo to match against.
            prompt_events: Optional client timestamps of when each step was shown.

        Returns:
            The decision and every check behind it.
        """
        self.ensure_available()
        ext = self._validate_video(video, filename)
        self._validate_reference(reference_image)

        try:
            session = self._store.consume(session_id, subject_id)
        except VerificationSubjectMismatchError:
            logger.warning("Verification subject mismatch", extra={"session_id": session_id})
            raise
        if session is None:
            raise VerificationSessionNotFoundError()

        # Exact-copy replay only: any re-encode changes the hash. The fresh
        # digits and lip sync are what stop an old recording.
        fingerprint = hashlib.sha256(video).hexdigest()
        if not self._store.mark_video_seen(fingerprint, _REPLAY_MEMORY_SECONDS):
            logger.warning("Verification video replayed", extra={"session_id": session_id})
            raise VerificationReplayError()

        started = time.monotonic()
        try:
            data, transcript, stt_error = await self._analyse(
                video, ext, reference_image, session.language
            )
        except TimeoutError:
            # Not the user's fault: let the same recording be sent again.
            self._store.forget_video(fingerprint)
            raise InvalidVerificationMediaError(
                "The video took too long to analyse. Try a shorter recording.", status_code=504
            )

        checks = self.build_checks(session, data, transcript, stt_error, prompt_events or [])
        decision, reasons, retry = decide(checks)
        elapsed = int((time.monotonic() - started) * 1000)
        metrics.verification_finished(decision.value, reasons, elapsed / 1000)
        logger.info(
            "Verification completed",
            extra={
                "session_id": session_id,
                "decision": decision.value,
                "reasons": reasons,
                "processing_ms": elapsed,
            },
        )
        result = VerificationResult(
            session_id=session_id,
            subject_id=subject_id,
            decision=decision,
            reasons=reasons,
            checks=checks,
            retry_allowed=retry,
            processing_ms=elapsed,
            debug=self._debug_traces(data, transcript),
        )
        if self._evidence is not None and self._evidence.wanted(decision.value):
            result.evidence_saved = await self._save_evidence(
                session, video, ext, reference_image, result, transcript
            )
        return result

    async def _save_evidence(
        self,
        session: VerificationSession,
        video: bytes,
        ext: str,
        reference: bytes | None,
        result: VerificationResult,
        transcript: str | None,
    ) -> bool:
        """Keep the attempt for human review. A failure is logged, never raised."""
        if self._evidence is None:
            return False
        record = result.model_dump(mode="json", exclude={"debug", "evidence_saved"})
        record["review"] = {
            "language": session.language,
            "expected_actions": [a.value for a in session.challenge.actions],
            "expected_digits": session.challenge.digits,
            "transcript": transcript,
        }
        try:
            await asyncio.to_thread(
                self._evidence.save, session.session_id, video, ext, reference, record
            )
            return True
        except OSError as exc:
            logger.error("Could not save review evidence", extra={"error": str(exc)})
            return False

    def _debug_traces(self, data: Measurements, transcript: str | None) -> dict[str, Any] | None:
        """Per-frame traces for calibration, in development only.

        These include the transcript and face measurements, which the
        privacy rules keep out of every other response, so both the setting
        and a development environment are required.
        """
        s = self.settings
        if not (s.VERIFICATION_DEBUG_TRACES and s.ENVIRONMENT == "development"):
            return None
        obs = data.observations

        def r(v: float | None, n: int = 2) -> float | None:
            return None if v is None else round(v, n)

        return {
            "t": [round(t, 2) for t in data.frame_times],
            "yaw": [r(o.yaw - data.base_yaw if o.yaw is not None else None, 1) for o in obs],
            "pitch": [
                r(o.pitch - data.base_pitch if o.pitch is not None else None, 1) for o in obs
            ],
            "jaw_open": [r(o.jaw_open, 3) for o in obs],
            "faces": [o.face_count for o in obs],
            "loudness": [
                round(v, 4)
                for v in signals.frame_loudness(
                    data.frame_times, data.audio_samples, data.audio_rate
                )
            ],
            "base_yaw": round(data.base_yaw, 1),
            "base_pitch": round(data.base_pitch, 1),
            "turn_threshold": s.VERIFICATION_TURN_THRESHOLD_DEGREES,
            "pitch_threshold": s.VERIFICATION_PITCH_THRESHOLD_DEGREES,
            "transcript": transcript,
        }

    def _measure(self, video: bytes, ext: str, reference: bytes | None) -> Measurements:
        """Decode and measure the video. Runs in a worker thread."""
        s = self.settings
        with self._decode(
            video,
            ext,
            fps=s.VERIFICATION_ANALYSIS_FPS,
            max_duration=s.VERIFICATION_MAX_DURATION_SECONDS,
            timeout=float(s.VERIFICATION_PROCESSING_TIMEOUT_SECONDS),
        ) as media:
            observations = self._analyzer_factory(s).analyze(media.frames, media.frame_times)
            _, base_yaw, base_pitch = signals.detect_head_moves(
                observations,
                s.VERIFICATION_TURN_THRESHOLD_DEGREES,
                s.VERIFICATION_PITCH_THRESHOLD_DEGREES,
            )
            picks = signals.pick_frontal_frames(observations, base_yaw, base_pitch, limit=5)
            embedder = self._embedder_factory(s)
            embeddings = [e for e in (embedder.embed_file(media.frames[i]) for i in picks) if e]
            # MediaPipe misses a smaller second face; a second detector on
            # every third frame catches someone behind the user or a photo
            # held beside them.
            scan = [i for i, o in enumerate(observations) if o.face_count >= 1][::_FACE_SCAN_STRIDE]
            extra = sum(1 for i in scan if embedder.count_faces(media.frames[i]) > 1)
            reference_embedding = embedder.embed_bytes(reference) if reference else None
            max_frames = int(s.VERIFICATION_MAX_DURATION_SECONDS * s.VERIFICATION_ANALYSIS_FPS)
            return Measurements(
                duration=media.duration,
                frame_times=media.frame_times,
                observations=observations,
                audio_samples=media.audio_samples,
                audio_rate=media.audio_rate,
                wav_bytes=media.wav_bytes,
                embeddings=embeddings,
                reference_embedding=reference_embedding,
                reference_given=reference is not None,
                base_yaw=base_yaw,
                base_pitch=base_pitch,
                truncated=len(media.frames) > max_frames,
                scanned_frames=len(scan),
                extra_face_frames=extra,
            )

    async def _analyse(
        self, video: bytes, ext: str, reference: bytes | None, language: str
    ) -> tuple[Measurements, str | None, str | None]:
        """Measure and transcribe within one deadline and one concurrency slot.

        A worker thread cannot be stopped from outside. If the deadline passes
        the caller gets its 504 at once, but the slot stays taken until the
        thread really finishes, so ``VERIFICATION_MAX_CONCURRENT`` holds even
        under slow input.

        Raises:
            TimeoutError: When the deadline passes.
        """
        deadline = time.monotonic() + self.settings.VERIFICATION_PROCESSING_TIMEOUT_SECONDS
        await asyncio.wait_for(self._semaphore.acquire(), max(0.0, deadline - time.monotonic()))
        work = asyncio.ensure_future(asyncio.to_thread(self._measure, video, ext, reference))
        work.add_done_callback(lambda _: self._semaphore.release())
        try:
            data = await asyncio.wait_for(
                asyncio.shield(work), max(0.0, deadline - time.monotonic())
            )
        except TimeoutError:
            work.add_done_callback(_discard_result)
            raise
        transcript, stt_error = await asyncio.wait_for(
            self._transcribe(data, language), max(0.1, deadline - time.monotonic())
        )
        return data, transcript, stt_error

    async def _transcribe(self, data: Measurements, language: str) -> tuple[str | None, str | None]:
        """Transcribe the audio, returning ``(text, error)``."""
        if not data.wav_bytes:
            return None, None
        if self._stt is None:
            return None, "no speech-to-text provider configured"
        try:
            wav = await asyncio.to_thread(normalize_wav, data.wav_bytes)
            result = await self._stt.transcribe(wav, "speech.wav", language)
            return result.text, None
        except Exception as exc:  # noqa: BLE001 - any provider failure means "could not check"
            logger.warning("Verification transcription failed", extra={"error": str(exc)})
            return None, type(exc).__name__

    # ------------------------------------------------------------------
    # Checks (pure: measurements in, results out)
    # ------------------------------------------------------------------

    def build_checks(
        self,
        session: VerificationSession,
        data: Measurements,
        transcript: str | None,
        stt_error: str | None,
        prompt_events: list[PromptEvent],
    ) -> dict[str, CheckResult]:
        """Run every check against the measurements.

        Args:
            session: The session being answered.
            data: Measurements from the video.
            transcript: Speech recognition text, or None.
            stt_error: Why transcription failed, or None.
            prompt_events: Client timestamps of when each step was shown.

        Returns:
            Results keyed by check name, in a stable order.
        """
        s = self.settings
        checks: dict[str, CheckResult] = {}
        shown = {e.step: e.shown_at for e in prompt_events}
        actions = session.challenge.actions

        # --- media -----------------------------------------------------
        media_details = {"duration_seconds": data.duration, "frames": len(data.frame_times)}
        if data.truncated or data.duration > s.VERIFICATION_MAX_DURATION_SECONDS:
            checks["media"] = CheckResult(
                status=CheckStatus.FAILED, reason="video_too_long", details=media_details
            )
        elif data.duration < s.VERIFICATION_MIN_DURATION_SECONDS:
            checks["media"] = CheckResult(
                status=CheckStatus.FAILED, reason="video_too_short", details=media_details
            )
        else:
            checks["media"] = CheckResult(status=CheckStatus.PASSED, details=media_details)

        moves, _, _ = signals.detect_head_moves(
            data.observations,
            s.VERIFICATION_TURN_THRESHOLD_DEGREES,
            s.VERIFICATION_PITCH_THRESHOLD_DEGREES,
        )

        # --- face presence ---------------------------------------------
        # The detector often loses the face at the far point of a turn; those
        # frames are part of the requested movement, not a face leaving.
        presence = signals.face_presence(data.observations, [(m.start, m.end) for m in moves])
        presence_details = {
            "single_face_ratio": round(presence.single_face_ratio, 3),
            "no_face_frames": presence.no_face_frames,
            "multi_face_frames": presence.multi_face_frames,
        }
        presence_details["extra_face_frames"] = data.extra_face_frames
        if (presence.frames and presence.multi_face_frames > 0.1 * presence.frames) or (
            data.scanned_frames and data.extra_face_frames > _EXTRA_FACE_SHARE * data.scanned_frames
        ):
            checks["face_presence"] = CheckResult(
                status=CheckStatus.FAILED, reason="multiple_faces", details=presence_details
            )
        elif presence.single_face_ratio < s.VERIFICATION_MIN_SINGLE_FACE_RATIO:
            checks["face_presence"] = CheckResult(
                status=CheckStatus.FAILED, reason="face_not_visible", details=presence_details
            )
        else:
            checks["face_presence"] = CheckResult(
                status=CheckStatus.PASSED, details=presence_details
            )

        # --- head movements --------------------------------------------
        order = signals.check_move_order(moves, actions, s.VERIFICATION_MAX_EXTRA_HEAD_MOVES)
        move_details = {
            "expected": [a.value for a in actions],
            "detected": [
                {
                    "action": m.action.value,
                    "start": round(m.start, 2),
                    "peak_degrees": m.peak_degrees,
                }
                for m in moves
            ],
            "missing": [a.value for a in order.missing],
            "extra_moves": order.extra_moves,
        }
        checks["head_movements"] = CheckResult(
            status=CheckStatus.PASSED if order.passed else CheckStatus.FAILED,
            reason=None if order.passed else "challenge_not_followed",
            details=move_details,
        )

        # --- prompt timing (client-reported, so soft) -------------------
        if not shown or not order.passed:
            checks["prompt_timing"] = CheckResult(
                status=CheckStatus.SKIPPED,
                reason="no_prompt_events" if not shown else "challenge_not_followed",
            )
        else:
            latencies = signals.prompt_latencies(
                order.matched, [shown.get(i) for i in range(len(actions))]
            )
            odd = [lat for lat in latencies if lat is not None and not 0.15 <= lat <= 10.0]
            checks["prompt_timing"] = CheckResult(
                status=CheckStatus.WARNING if odd else CheckStatus.PASSED,
                reason="unusual_reaction_time" if odd else None,
                details={"latencies_seconds": latencies},
            )

        # --- speech present --------------------------------------------
        # Two independent signals. The audio level is the guard against speech
        # recognition inventing words from silence. Recognised digits rescue a
        # noisy room, where the level alone cannot separate voice from
        # background, but only when they are THIS session's digits: Whisper's
        # classic hallucination on silence, "Thank you for watching.", reads as
        # the digit 4 ("for"), while it cannot invent a random 4-digit code.
        activity = signals.speech_activity(data.audio_samples, data.audio_rate)
        loud_enough = activity.speech_seconds >= s.VERIFICATION_MIN_SPEECH_SECONDS
        expected = session.challenge.digits
        heard = extract_digits(transcript, session.language) if transcript is not None else ""
        recognised, _ = digits_match(expected, heard, s.VERIFICATION_DIGIT_MAX_EDITS)
        has_speech = loud_enough or recognised
        speech_details = {
            "speech_seconds": activity.speech_seconds,
            "first_speech": activity.first_speech,
            "last_speech": activity.last_speech,
            "noise_floor": activity.noise_floor,
            "detected_by": (
                "audio_level" if loud_enough else ("speech_recognition" if recognised else None)
            ),
        }
        checks["speech"] = CheckResult(
            status=CheckStatus.PASSED if has_speech else CheckStatus.FAILED,
            reason=None if has_speech else "no_speech",
            details=speech_details,
        )

        # --- spoken digits ---------------------------------------------
        if not has_speech:
            checks["spoken_digits"] = CheckResult(status=CheckStatus.SKIPPED, reason="no_speech")
        elif transcript is None:
            checks["spoken_digits"] = CheckResult(
                status=CheckStatus.WARNING,
                reason="speech_recognition_unavailable",
                details={"error": stt_error},
            )
        else:
            matched, distance = digits_match(expected, heard, s.VERIFICATION_DIGIT_MAX_EDITS)
            digit_details: dict[str, Any] = {
                "expected_length": len(expected),
                "heard_length": len(heard),
                "edit_distance": distance,
            }
            # Answering before the digits were shown means the answer was
            # prepared. A word or a cough during the head moves is normal, so
            # this needs most of the speech to come before the prompt.
            speak_shown = shown.get(len(actions))
            early_seconds = (
                signals.speech_seconds_before(activity, speak_shown - 0.2)
                if speak_shown is not None
                else 0.0
            )
            early = (
                activity.speech_seconds > 0
                and early_seconds >= _EARLY_SPEECH_SHARE * activity.speech_seconds
            )
            if not matched and not heard:
                # Speech was there but no digit was recognised at all: a quiet
                # or muffled voice, not a wrong answer. A person decides.
                checks["spoken_digits"] = CheckResult(
                    status=CheckStatus.WARNING, reason="speech_unclear", details=digit_details
                )
            elif not matched:
                checks["spoken_digits"] = CheckResult(
                    status=CheckStatus.FAILED, reason="wrong_digits", details=digit_details
                )
            elif early:
                checks["spoken_digits"] = CheckResult(
                    status=CheckStatus.WARNING, reason="spoke_before_prompt", details=digit_details
                )
            else:
                checks["spoken_digits"] = CheckResult(
                    status=CheckStatus.PASSED, details=digit_details
                )

        # --- lip sync ----------------------------------------------------
        if not has_speech:
            checks["lip_sync"] = CheckResult(status=CheckStatus.SKIPPED, reason="no_speech")
        elif not loud_enough:
            # Speech was recognised but cannot be located in time, so the mouth
            # cannot be lined up with it. Never pass that silently: a photo
            # held up in a noisy room would otherwise skip the one check that
            # catches it.
            checks["lip_sync"] = CheckResult(
                status=CheckStatus.WARNING,
                reason="audio_too_noisy_for_lip_sync",
                details={"speech_seconds": activity.speech_seconds},
            )
        else:
            sync = signals.lip_sync(
                data.frame_times,
                [o.jaw_open for o in data.observations],
                data.audio_samples,
                data.audio_rate,
                activity,
                frontal=[
                    o.yaw is not None
                    and o.pitch is not None
                    and abs(o.yaw - data.base_yaw) <= _FRONTAL_DEGREES
                    and abs(o.pitch - data.base_pitch) <= _FRONTAL_DEGREES
                    for o in data.observations
                ],
            )
            sync_details: dict[str, Any] = {
                "correlation": sync.correlation,
                "lag_frames": sync.lag_frames,
                "mouth_activity": sync.mouth_activity,
                "quiet_mouth_activity": sync.quiet_mouth_activity,
                "offset_seconds": sync.offset_seconds,
                "offset_gain": sync.offset_gain,
                "frames_used": sync.frames_used,
            }
            ratio = (
                sync.mouth_activity / sync.quiet_mouth_activity
                if sync.quiet_mouth_activity > 0
                else None
            )
            sync_details["mouth_speech_ratio"] = round(ratio, 2) if ratio is not None else None
            weak = sync.correlation < s.VERIFICATION_LIPSYNC_MIN_CORRELATION
            if sync.frames_used >= 5 and sync.mouth_activity < _MIN_MOUTH_ACTIVITY:
                # Practically no mouth movement while a voice is heard.
                still = sync.correlation < _PHOTO_MAX_CORRELATION
                checks["lip_sync"] = CheckResult(
                    status=CheckStatus.FAILED if still else CheckStatus.WARNING,
                    reason="mouth_not_moving" if still else "lip_sync_weak",
                    details=sync_details,
                )
            elif (
                abs(sync.offset_seconds) >= _OFFSET_SECONDS
                and sync.offset_gain >= _OFFSET_GAIN
                and sync.correlation + sync.offset_gain >= _OFFSET_MIN_CORRELATION
            ):
                # Voice and mouth line up far better at a large time shift:
                # audio dubbed or spliced onto the video. Checked before the
                # photo rule below: a shifted voice leaves the mouth moving
                # during "silence", which that rule would misread as jitter.
                checks["lip_sync"] = CheckResult(
                    status=CheckStatus.WARNING, reason="audio_video_offset", details=sync_details
                )
            elif sync.frames_used >= 5 and ratio is not None and ratio < _MOUTH_SPEECH_RATIO:
                # The mouth moves no more while speaking than while silent: a
                # photo or mask, where all the "movement" is jitter from the
                # head turning. Rejected unless the mouth also follows the
                # voice convincingly; jitter lined up with a voice by chance
                # measured 0.26-0.32, genuine speakers 0.78-0.87.
                photo_like = sync.correlation < _PHOTO_MAX_CORRELATION
                checks["lip_sync"] = CheckResult(
                    status=CheckStatus.FAILED if photo_like else CheckStatus.WARNING,
                    reason="mouth_not_moving" if photo_like else "mouth_moves_while_silent",
                    details=sync_details,
                )
            elif weak:
                checks["lip_sync"] = CheckResult(
                    status=CheckStatus.WARNING, reason="lip_sync_weak", details=sync_details
                )
            else:
                checks["lip_sync"] = CheckResult(status=CheckStatus.PASSED, details=sync_details)

        # --- identity across the video ----------------------------------
        consistency = signals.identity_consistency(data.embeddings)
        identity_details = {
            "samples": consistency.samples,
            "min_similarity": consistency.min_similarity,
            "mean_similarity": consistency.mean_similarity,
        }
        if consistency.samples < 2:
            checks["identity_consistency"] = CheckResult(
                status=CheckStatus.WARNING, reason="too_few_clear_frames", details=identity_details
            )
        elif consistency.min_similarity < s.VERIFICATION_FACE_MATCH_THRESHOLD:
            checks["identity_consistency"] = CheckResult(
                status=CheckStatus.FAILED, reason="identity_changed", details=identity_details
            )
        else:
            checks["identity_consistency"] = CheckResult(
                status=CheckStatus.PASSED, details=identity_details
            )

        # --- match against the reference photo ---------------------------
        if not data.reference_given:
            checks["reference_match"] = CheckResult(
                status=CheckStatus.SKIPPED, reason="no_reference_image"
            )
        elif data.reference_embedding is None:
            checks["reference_match"] = CheckResult(
                status=CheckStatus.WARNING, reason="reference_photo_unusable"
            )
        elif not data.embeddings:
            checks["reference_match"] = CheckResult(
                status=CheckStatus.WARNING, reason="too_few_clear_frames"
            )
        else:
            similarity = signals.best_reference_similarity(
                data.embeddings, data.reference_embedding
            )
            threshold = s.VERIFICATION_FACE_MATCH_THRESHOLD
            match_details = {"similarity": similarity, "threshold": threshold}
            if similarity < threshold:
                checks["reference_match"] = CheckResult(
                    status=CheckStatus.FAILED, reason="face_mismatch", details=match_details
                )
            elif similarity < threshold + _FACE_MATCH_MARGIN:
                checks["reference_match"] = CheckResult(
                    status=CheckStatus.WARNING,
                    reason="face_match_borderline",
                    details=match_details,
                )
            else:
                checks["reference_match"] = CheckResult(
                    status=CheckStatus.PASSED, details=match_details
                )

        # --- presentation attack detection --------------------------------
        checks["presentation_attack"] = CheckResult(
            status=CheckStatus.SKIPPED,
            reason="pad_provider_not_configured",
            details={
                "note": "No certified spoof detector is configured. The random challenge, "
                "lip sync and identity checks stop photos and pre-recorded videos, "
                "not real-time face swaps."
            },
        )
        return checks
