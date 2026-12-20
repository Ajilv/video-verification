"""Tests for VerificationService using synthetic media and fake vision components."""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.common.exceptions import (
    InvalidVerificationMediaError,
    UnsupportedLanguageError,
    VerificationReplayError,
    VerificationSessionNotFoundError,
    VerificationSubjectMismatchError,
    VerificationUnavailableError,
)
from app.config import Settings
from app.modules.speech.models import TranscriptionResult
from app.modules.verification.models import (
    CheckStatus,
    Decision,
    HeadAction,
    MediaBundle,
    PromptEvent,
)
from app.modules.verification.service import VerificationService
from tests.verification_helpers import FPS, Scenario, Segment, build, segments_for

SAME = [1.0, 0.1, 0.0, 0.05]
OTHER = [0.0, 0.1, 1.0, 0.0]

DIGIT_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def make_settings(**overrides) -> Settings:
    values = {
        "ENVIRONMENT": "development",
        "OPENAI_API_KEY": "test",
        "VIDEO_VERIFICATION_ENABLED": True,
        "VERIFICATION_ACTION_COUNT": 2,
        "VERIFICATION_DIGIT_COUNT": 4,
    }
    values.update(overrides)
    return Settings(**values)


class Harness:
    """Wires a VerificationService to a scripted scenario."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or make_settings()
        self.scenario: Scenario | None = None
        self.embeddings: list[list[float] | None] = []
        self.reference_embedding: list[float] | None = SAME
        self.extra_face_frames: set[int] = set()
        self.transcript = ""
        self.stt = MagicMock()
        self.stt.transcribe = AsyncMock(side_effect=self._transcribe)
        self.service = VerificationService(
            self.settings,
            stt_provider=self.stt,
            analyzer_factory=lambda s: self,
            embedder_factory=lambda s: self,
            vision_check=lambda s: None,
            media_decoder=self._decode,
        )
        self._embed_calls = 0

    async def _transcribe(self, *_args, **_kwargs):
        return TranscriptionResult(text=self.transcript, provider="fake")

    @contextmanager
    def _decode(self, video, ext, fps, max_duration, timeout):
        sc = self.scenario
        assert sc is not None
        yield MediaBundle(
            duration=round(max(len(sc.frame_times) / FPS, len(sc.samples) / sc.rate), 2),
            fps=FPS,
            frame_times=sc.frame_times,
            audio_samples=sc.samples,
            audio_rate=sc.rate,
            wav_bytes=b"RIFF-fake" if sc.samples else b"",
            frames=[f"frame-{i}.jpg" for i in range(len(sc.frame_times))],
        )

    # Analyzer
    def analyze(self, frame_paths, frame_times):
        assert self.scenario is not None
        return self.scenario.observations

    # Embedder
    def embed_file(self, path):
        if not self.embeddings:
            return SAME
        value = self.embeddings[min(self._embed_calls, len(self.embeddings) - 1)]
        self._embed_calls += 1
        return value

    def embed_bytes(self, data):
        return self.reference_embedding

    def count_faces(self, path):
        index = int(path.split("-")[1].split(".")[0])
        return 2 if index in self.extra_face_frames else 1

    # Helpers
    def session(self, subject="user-1", language="en"):
        return self.service.create_session(subject, language)

    def follow(self, session, **build_kwargs):
        actions = [HeadAction(a) for a in session.challenge.actions]
        self.scenario = build(segments_for(actions), **build_kwargs)
        self.transcript = " ".join(DIGIT_WORDS[int(d)] for d in session.challenge.digits)

    async def submit(self, session, video=b"video-bytes", subject="user-1", **kwargs):
        return await self.service.verify(
            session_id=session.session_id,
            subject_id=subject,
            video=video,
            filename=kwargs.pop("filename", "clip.webm"),
            **kwargs,
        )


@pytest.fixture
def harness():
    return Harness()


def _swap(actions):
    return list(reversed(actions))


class TestCreateSession:
    def test_issues_challenge(self, harness):
        session = harness.session(language="en-GB")
        assert session.language == "en"
        assert len(session.challenge.actions) == 2
        assert len(session.challenge.digits) == 4
        assert session.challenge.steps[-1].type == "speak_digits"
        assert session.expires_at.tzinfo is not None

    def test_hindi_is_allowed(self, harness):
        assert harness.session(language="hi").language == "hi"

    def test_unsupported_language(self, harness):
        with pytest.raises(UnsupportedLanguageError):
            harness.session(language="xx")

    def test_disabled(self):
        h = Harness(make_settings(VIDEO_VERIFICATION_ENABLED=False))
        with pytest.raises(VerificationUnavailableError):
            h.session()

    def test_vision_check_runs_once(self):
        check = MagicMock()
        service = VerificationService(make_settings(), vision_check=check)
        service.create_session("u", "en")
        service.create_session("u", "en")
        check.assert_called_once()

    def test_vision_unavailable_propagates(self):
        def broken(_settings):
            raise VerificationUnavailableError("models missing")

        service = VerificationService(make_settings(), vision_check=broken)
        with pytest.raises(VerificationUnavailableError):
            service.create_session("u", "en")


class TestGenuineAttempt:
    async def test_follows_the_challenge_and_is_approved(self, harness):
        session = harness.session()
        harness.follow(session)
        result = await harness.submit(session, reference_image=b"photo")
        assert result.decision == Decision.APPROVED, result.checks
        assert result.reasons == []
        statuses = {k: v.status for k, v in result.checks.items()}
        assert statuses["head_movements"] == CheckStatus.PASSED
        assert statuses["spoken_digits"] == CheckStatus.PASSED
        assert statuses["lip_sync"] == CheckStatus.PASSED
        assert statuses["identity_consistency"] == CheckStatus.PASSED
        assert statuses["reference_match"] == CheckStatus.PASSED
        assert statuses["presentation_attack"] == CheckStatus.SKIPPED
        harness.stt.transcribe.assert_awaited_once()
        assert harness.stt.transcribe.await_args.args[2] == "en"

    async def test_without_reference_image_skips_match(self, harness):
        session = harness.session()
        harness.follow(session)
        result = await harness.submit(session)
        assert result.decision == Decision.APPROVED
        assert result.checks["reference_match"].status == CheckStatus.SKIPPED

    async def test_prompt_timing_passes_for_natural_reactions(self, harness):
        session = harness.session()
        harness.follow(session)
        starts = harness.scenario.segment_starts
        events = [
            PromptEvent(step=0, shown_at=starts[1] - 0.5),
            PromptEvent(step=1, shown_at=starts[4] - 0.5),
            PromptEvent(step=2, shown_at=starts[7] - 0.3),
        ]
        result = await harness.submit(session, prompt_events=events)
        assert result.checks["prompt_timing"].status == CheckStatus.PASSED
        assert result.decision == Decision.APPROVED

    async def test_one_misheard_digit_still_passes(self, harness):
        session = harness.session()
        harness.follow(session)
        wrong = str((int(session.challenge.digits[-1]) + 1) % 10)
        harness.transcript = " ".join(session.challenge.digits[:-1]) + " " + wrong
        result = await harness.submit(session)
        assert result.checks["spoken_digits"].status == CheckStatus.PASSED


class TestRejections:
    async def test_wrong_movement_order(self, harness):
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        harness.follow(session)
        harness.scenario = build(segments_for(_swap(actions)))
        result = await harness.submit(session)
        assert result.decision == Decision.REJECTED
        assert "challenge_not_followed" in result.reasons
        assert result.retry_allowed is True

    async def test_no_movement(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.scenario = build([Segment(2.0), Segment(2.5, speaking=True), Segment(0.5)])
        result = await harness.submit(session)
        assert "challenge_not_followed" in result.reasons

    async def test_wrong_digits(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.transcript = (
            "one one one one" if session.challenge.digits[:2] != "11" else "two two"
        )
        result = await harness.submit(session)
        assert "wrong_digits" in result.reasons

    async def test_silent_video(self, harness):
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        harness.scenario = build(segments_for(actions, speak=False), silent=True)
        result = await harness.submit(session)
        assert "no_speech" in result.reasons
        assert result.checks["spoken_digits"].status == CheckStatus.SKIPPED
        assert result.checks["lip_sync"].status == CheckStatus.SKIPPED
        harness.stt.transcribe.assert_not_awaited()

    async def test_photo_with_played_voice(self, harness):
        # A still face (photo, mask) while a recording of the digits plays.
        session = harness.session()
        harness.follow(session, mouth_moves=False)
        result = await harness.submit(session)
        assert "mouth_not_moving" in result.reasons
        assert result.decision == Decision.REJECTED

    async def test_photo_with_head_turn_jitter(self, harness):
        # A photo turned in front of the camera: the mouth reading jitters
        # everywhere (measured 0.017 on real models, above the still-mouth
        # floor), but no more while the voice plays than while silent.
        session = harness.session()
        harness.follow(session, mouth_moves=False, jaw_jitter=0.04)
        result = await harness.submit(session)
        lip = result.checks["lip_sync"]
        assert lip.details["mouth_activity"] > 0.01
        assert lip.details["mouth_speech_ratio"] < 1.5
        assert lip.reason == "mouth_not_moving"
        assert result.decision == Decision.REJECTED

    async def test_genuine_speaker_with_jitter_still_passes(self, harness):
        session = harness.session()
        harness.follow(session, jaw_jitter=0.02)
        result = await harness.submit(session)
        assert result.checks["lip_sync"].status == CheckStatus.PASSED
        assert result.decision == Decision.APPROVED

    async def test_silence_with_invented_words_is_no_speech(self, harness):
        # Whisper's classic hallucination on silence contains no digits, so it
        # cannot rescue a silent clip.
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        harness.scenario = build(segments_for(actions, speak=False), silent=False)
        harness.transcript = "Thank you for watching."
        result = await harness.submit(session)
        assert result.checks["speech"].reason == "no_speech"
        assert result.decision == Decision.REJECTED

    async def test_face_changes_mid_video(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.embeddings = [SAME, SAME, OTHER, OTHER, SAME]
        result = await harness.submit(session)
        assert "identity_changed" in result.reasons
        assert result.retry_allowed is False

    async def test_different_person_from_reference(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.reference_embedding = OTHER
        result = await harness.submit(session, reference_image=b"photo")
        assert "face_mismatch" in result.reasons
        assert result.retry_allowed is False

    async def test_second_person_in_frame(self, harness):
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        harness.follow(session)
        segs = segments_for(actions)
        for seg in segs:
            seg.faces = 2
        harness.scenario = build(segs)
        result = await harness.submit(session)
        assert "multiple_faces" in result.reasons

    async def test_face_mostly_out_of_frame(self, harness):
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        harness.follow(session)
        harness.scenario = build(segments_for(actions) + [Segment(6.0, faces=0)])
        result = await harness.submit(session)
        assert "face_not_visible" in result.reasons

    async def test_too_short(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.scenario = build([Segment(1.0, speaking=True)])
        result = await harness.submit(session)
        assert "video_too_short" in result.reasons

    async def test_too_long(self):
        h = Harness(
            make_settings(
                VERIFICATION_MAX_DURATION_SECONDS=5.0, VERIFICATION_MIN_DURATION_SECONDS=1.0
            )
        )
        session = h.session()
        h.follow(session)
        result = await h.submit(session)
        assert "video_too_long" in result.reasons


class TestReview:
    async def test_dubbed_voice_goes_to_review(self, harness):
        # The voice is two seconds behind the mouth, as in a dubbed or spliced clip.
        session = harness.session()
        harness.follow(session, audio_offset=2.0)
        result = await harness.submit(session)
        assert result.checks["lip_sync"].status == CheckStatus.WARNING
        assert result.checks["lip_sync"].reason == "audio_video_offset"
        assert result.checks["lip_sync"].details["offset_seconds"] == pytest.approx(2.0, abs=0.2)
        assert result.decision == Decision.REVIEW

    async def test_slightly_late_voice_goes_to_review(self, harness):
        session = harness.session()
        harness.follow(session, audio_offset=0.9)
        result = await harness.submit(session)
        assert result.checks["lip_sync"].reason == "audio_video_offset"
        assert result.decision == Decision.REVIEW

    async def test_recognised_digits_in_a_very_noisy_room(self, harness):
        # The voice is too quiet against the noise to time it, but speech
        # recognition still heard the right digits: speech is present, the
        # digits pass, and lip sync cannot be measured, so a person reviews it.
        session = harness.session()
        harness.follow(session, voice_level=0.03, noise_level=0.03)
        result = await harness.submit(session)
        assert result.checks["speech"].status == CheckStatus.PASSED
        assert result.checks["speech"].details["detected_by"] == "speech_recognition"
        assert result.checks["spoken_digits"].status == CheckStatus.PASSED
        assert result.checks["lip_sync"].reason == "audio_too_noisy_for_lip_sync"
        assert result.decision == Decision.REVIEW

    async def test_borderline_face_match_goes_to_review(self, harness):
        session = harness.session()
        harness.follow(session)
        t = harness.settings.VERIFICATION_FACE_MATCH_THRESHOLD
        # A vector whose cosine with SAME sits just above the threshold.
        import math

        a = [v / math.sqrt(sum(x * x for x in SAME)) for v in SAME]
        perp = [0.0, 0.0, 0.0, 1.0]
        dot = sum(x * y for x, y in zip(a, perp, strict=True))
        perp = [p - dot * x for p, x in zip(perp, a, strict=True)]
        norm = math.sqrt(sum(p * p for p in perp))
        perp = [p / norm for p in perp]
        c = t + 0.02
        harness.reference_embedding = [
            c * x + math.sqrt(1 - c * c) * p for x, p in zip(a, perp, strict=True)
        ]
        result = await harness.submit(session, reference_image=b"photo")
        assert result.checks["reference_match"].status == CheckStatus.WARNING
        assert result.decision == Decision.REVIEW
        assert "face_match_borderline" in result.reasons

    async def test_reference_without_a_face(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.reference_embedding = None
        result = await harness.submit(session, reference_image=b"landscape")
        assert result.checks["reference_match"].reason == "reference_photo_unusable"
        assert result.decision == Decision.REVIEW

    async def test_no_clear_frames(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.embeddings = [None]
        result = await harness.submit(session, reference_image=b"photo")
        assert result.checks["identity_consistency"].reason == "too_few_clear_frames"
        assert result.checks["reference_match"].reason == "too_few_clear_frames"

    async def test_speech_recognition_failure(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.stt.transcribe = AsyncMock(side_effect=RuntimeError("provider down"))
        result = await harness.submit(session)
        assert result.checks["spoken_digits"].reason == "speech_recognition_unavailable"
        assert result.decision == Decision.REVIEW

    async def test_no_stt_provider(self):
        h = Harness()
        h.service._stt = None
        session = h.session()
        h.follow(session)
        result = await h.submit(session)
        assert result.checks["spoken_digits"].reason == "speech_recognition_unavailable"

    async def test_speaking_before_the_prompt(self, harness):
        session = harness.session()
        harness.follow(session)
        speak_start = harness.scenario.segment_starts[-2]
        result = await harness.submit(
            session, prompt_events=[PromptEvent(step=2, shown_at=speak_start + 1.5)]
        )
        assert result.checks["spoken_digits"].reason == "spoke_before_prompt"

    async def test_implausibly_fast_reaction(self, harness):
        session = harness.session()
        harness.follow(session)
        starts = harness.scenario.segment_starts
        result = await harness.submit(
            session, prompt_events=[PromptEvent(step=0, shown_at=starts[1] + 0.5)]
        )
        assert result.checks["prompt_timing"].reason == "unusual_reaction_time"


class TestSessionRules:
    async def test_session_is_single_use(self, harness):
        session = harness.session()
        harness.follow(session)
        await harness.submit(session, video=b"first")
        with pytest.raises(VerificationSessionNotFoundError):
            await harness.submit(session, video=b"second")

    async def test_unknown_session(self, harness):
        session = harness.session()
        session.session_id = "made-up"
        with pytest.raises(VerificationSessionNotFoundError):
            await harness.submit(session)

    async def test_wrong_subject_does_not_burn_the_session(self, harness):
        # Review finding: the session was removed before the subject check, so
        # anyone with the session id could spend the real user's attempt.
        session = harness.session(subject="user-1")
        harness.follow(session)
        with pytest.raises(VerificationSubjectMismatchError):
            await harness.submit(session, subject="user-2")
        result = await harness.submit(session)
        assert result.decision == Decision.APPROVED

    async def test_new_session_replaces_the_subjects_open_one(self, harness):
        first = harness.session(subject="user-1")
        second = harness.session(subject="user-1")
        harness.follow(second)
        with pytest.raises(VerificationSessionNotFoundError):
            await harness.submit(first)
        assert (await harness.submit(second)).decision == Decision.APPROVED

    async def test_same_video_cannot_be_resubmitted(self, harness):
        first = harness.session()
        harness.follow(first)
        await harness.submit(first, video=b"same-bytes")
        second = harness.session()
        with pytest.raises(VerificationReplayError):
            await harness.submit(second, video=b"same-bytes")

    async def test_bad_format_does_not_burn_the_session(self, harness):
        session = harness.session()
        harness.follow(session)
        with pytest.raises(InvalidVerificationMediaError):
            await harness.submit(session, filename="clip.gif")
        result = await harness.submit(session)
        assert result.decision == Decision.APPROVED

    @pytest.mark.parametrize("filename", ["noextension", "clip.avi"])
    async def test_unsupported_formats(self, harness, filename):
        session = harness.session()
        with pytest.raises(InvalidVerificationMediaError):
            await harness.submit(session, filename=filename)

    async def test_empty_video(self, harness):
        session = harness.session()
        with pytest.raises(InvalidVerificationMediaError):
            await harness.submit(session, video=b"")

    async def test_oversized_video(self):
        h = Harness(make_settings(VERIFICATION_MAX_VIDEO_SIZE_MB=1))
        session = h.session()
        with pytest.raises(InvalidVerificationMediaError) as exc:
            await h.submit(session, video=b"x" * (1024 * 1024 + 1))
        assert exc.value.status_code == 413

    async def test_oversized_and_empty_reference(self):
        h = Harness(make_settings(VERIFICATION_MAX_IMAGE_SIZE_MB=1))
        session = h.session()
        with pytest.raises(InvalidVerificationMediaError):
            await h.submit(session, reference_image=b"x" * (1024 * 1024 + 1))
        with pytest.raises(InvalidVerificationMediaError):
            await h.submit(session, reference_image=b"")

    async def test_disabled_verify(self):
        h = Harness(make_settings(VIDEO_VERIFICATION_ENABLED=False))
        with pytest.raises(VerificationUnavailableError):
            await h.service.verify("s", "u", b"v", "a.webm")

    async def test_processing_timeout_keeps_the_slot_until_the_work_ends(self):
        # Review finding: on timeout the slot was released while the worker
        # thread kept running, so the concurrency cap did not hold.
        import asyncio
        import threading

        settings = make_settings(VERIFICATION_MAX_CONCURRENT=1)
        settings.VERIFICATION_PROCESSING_TIMEOUT_SECONDS = 0.2  # type: ignore[assignment]
        h = Harness(settings)
        session = h.session()
        h.follow(session)
        release = threading.Event()
        original = h.analyze

        def slow(paths, times):
            release.wait(5)
            return original(paths, times)

        h.analyze = slow  # type: ignore[method-assign]
        with pytest.raises(InvalidVerificationMediaError) as exc:
            await h.submit(session, video=b"clip")
        assert exc.value.status_code == 504
        assert h.service._semaphore.locked()  # the thread is still running
        release.set()
        for _ in range(100):
            if not h.service._semaphore.locked():
                break
            await asyncio.sleep(0.01)
        assert not h.service._semaphore.locked()

        # The same recording may be sent again: a timeout is not a replay.
        h.analyze = original  # type: ignore[method-assign]
        settings.VERIFICATION_PROCESSING_TIMEOUT_SECONDS = 30  # type: ignore[assignment]
        retry = h.session()
        h.follow(retry)
        assert (await h.submit(retry, video=b"clip")).decision == Decision.APPROVED

    async def test_result_carries_no_biometric_data(self, harness):
        session = harness.session()
        harness.follow(session)
        result = await harness.submit(session, reference_image=b"photo")
        dumped = result.model_dump_json()
        assert "embedding" not in dumped
        assert harness.transcript not in dumped
        # Neither the expected nor the heard digits appear in any detail value.
        strings = [
            str(v)
            for check in result.checks.values()
            for v in (check.details or {}).values()
            if isinstance(v, str | list)
        ]
        assert not any(session.challenge.digits in v for v in strings)
        assert set(result.checks["spoken_digits"].details or {}) == {
            "expected_length",
            "heard_length",
            "edit_distance",
        }


class TestDebugTraces:
    async def test_traces_in_development_when_enabled(self):
        h = Harness(make_settings(VERIFICATION_DEBUG_TRACES=True))
        session = h.session()
        h.follow(session)
        result = await h.submit(session)
        debug = result.debug
        assert debug is not None
        n = len(debug["t"])
        assert n == len(debug["yaw"]) == len(debug["jaw_open"]) == len(debug["loudness"])
        assert max(abs(v) for v in debug["yaw"] if v is not None) > 25
        assert debug["transcript"] == h.transcript

    async def test_no_traces_by_default(self, harness):
        session = harness.session()
        harness.follow(session)
        assert (await harness.submit(session)).debug is None

    async def test_never_outside_development(self):
        h = Harness(
            make_settings(
                VERIFICATION_DEBUG_TRACES=True,
                ENVIRONMENT="production",
                API_KEY="k",
            )
        )
        session = h.session()
        h.follow(session)
        assert (await h.submit(session)).debug is None


class TestMouthMovingWhileSilent:
    async def test_real_speaker_who_also_moves_mouth_while_silent_goes_to_review(self, harness):
        # Chewing or talking off-prompt: the mouth moves as much while silent as
        # while speaking, yet clearly follows the voice. Not a photo, so not a
        # rejection, but unusual enough for a person to look.
        import math

        session = harness.session()
        harness.follow(session)
        for k, obs in enumerate(harness.scenario.observations):
            if obs.t < 1.0:
                obs.jaw_open = 0.05 + 0.6 * (0.5 + 0.5 * math.sin(k * 1.7))
        result = await harness.submit(session)
        lip = result.checks["lip_sync"]
        assert lip.details["mouth_speech_ratio"] < 1.5
        assert lip.details["correlation"] >= 0.5
        assert lip.reason == "mouth_moves_while_silent"
        assert result.decision == Decision.REVIEW


class TestReviewFindings:
    """Regression tests for the internal review of 2026-12-18."""

    async def test_digits_read_one_at_a_time_with_pauses_are_approved(self, harness):
        # Mouth movement used to be measured only while the voice was loud;
        # with pauses between digits that left out every closure, and an
        # honest user following the instruction was rejected.
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        segs = segments_for(actions, speak=False)[:-2]
        for _ in session.challenge.digits:
            segs += [Segment(0.4, speaking=True), Segment(0.6)]
        harness.scenario = build(segs)
        harness.transcript = " ".join(DIGIT_WORDS[int(d)] for d in session.challenge.digits)
        result = await harness.submit(session)
        assert result.checks["lip_sync"].status == CheckStatus.PASSED, result.checks["lip_sync"]
        assert result.decision == Decision.APPROVED

    async def test_second_face_seen_only_by_the_second_detector_is_rejected(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.extra_face_frames = set(range(0, 200))
        result = await harness.submit(session)
        assert result.checks["face_presence"].reason == "multiple_faces"
        assert result.decision == Decision.REJECTED

    async def test_an_occasional_second_face_is_ignored(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.extra_face_frames = {9}
        result = await harness.submit(session)
        assert result.checks["face_presence"].status == CheckStatus.PASSED

    async def test_face_lost_during_turns_does_not_fail_presence(self, harness):
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        segs = [Segment(1.0)]
        for action in actions:
            yaw = (
                30
                if action == HeadAction.TURN_LEFT
                else -30
                if action == HeadAction.TURN_RIGHT
                else 0
            )
            pitch = 20 if action == HeadAction.LOOK_UP else 0
            if pitch:
                segs += [Segment(0.8, pitch=pitch), Segment(0.6)]
            else:
                segs += [
                    Segment(0.3, yaw=yaw),
                    Segment(0.8, faces=0),
                    Segment(0.3, yaw=yaw),
                    Segment(0.6),
                ]
        segs += [Segment(2.5, speaking=True), Segment(0.6)]
        harness.scenario = build(segs)
        harness.transcript = " ".join(DIGIT_WORDS[int(d)] for d in session.challenge.digits)
        result = await harness.submit(session)
        assert result.checks["face_presence"].status == CheckStatus.PASSED
        assert result.checks["head_movements"].status == CheckStatus.PASSED
        assert result.decision == Decision.APPROVED

    async def test_a_word_before_the_digits_prompt_is_not_answering_early(self, harness):
        session = harness.session()
        actions = [HeadAction(a) for a in session.challenge.actions]
        segs = segments_for(actions)
        segs.insert(1, Segment(0.3, speaking=True))  # "okay" during the head moves
        harness.scenario = build(segs)
        harness.transcript = "okay " + " ".join(
            DIGIT_WORDS[int(d)] for d in session.challenge.digits
        )
        speak_at = sum(seg.seconds for seg in segs[:-2])
        events = [PromptEvent(step=i, shown_at=0.5 + i) for i in range(len(actions))]
        events.append(PromptEvent(step=len(actions), shown_at=speak_at - 0.1))
        result = await harness.submit(session, prompt_events=events)
        assert result.checks["spoken_digits"].status == CheckStatus.PASSED

    async def test_answer_given_before_the_digits_prompt_goes_to_review(self, harness):
        session = harness.session()
        harness.follow(session)
        events = [PromptEvent(step=i, shown_at=0.5 + i) for i in range(2)]
        events.append(PromptEvent(step=2, shown_at=9.0))  # digits shown after the answer
        result = await harness.submit(session, prompt_events=events)
        assert result.checks["spoken_digits"].reason == "spoke_before_prompt"
