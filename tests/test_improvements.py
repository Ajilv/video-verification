"""Tests for attempt limits, the Redis store, quiet-speech handling, Urdu digits,
review evidence and metrics."""

import array
import io
import json
import os
import time
import wave
from unittest.mock import patch

import fakeredis
import pytest
from fastapi.testclient import TestClient

from app.common import metrics
from app.common.exceptions import (
    VerificationRateLimitedError,
    VerificationSubjectMismatchError,
    VerificationUnavailableError,
)
from app.config import get_settings
from app.main import app
from app.modules.verification.digits import digits_match, extract_digits
from app.modules.verification.evidence import EvidenceStore
from app.modules.verification.media import normalize_wav, pcm16_to_wav
from app.modules.verification.models import Challenge, CheckStatus, Decision, HeadAction
from app.modules.verification.router import build_session_store, get_verification_service
from app.modules.verification.store import InMemorySessionStore, RedisSessionStore
from tests.test_verification_service import Harness, make_settings


class Clock:
    def __init__(self, now: float = 1_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def harness():
    return Harness()


CHALLENGE = Challenge(actions=[HeadAction.TURN_LEFT, HeadAction.LOOK_UP], digits="4729")


# ---------------------------------------------------------------------------
# Attempt limits
# ---------------------------------------------------------------------------


class TestAttemptLimitInMemory:
    def test_allows_up_to_the_limit(self):
        store = InMemorySessionStore(clock=Clock())
        assert [store.record_attempt("u1", 3, 900) for _ in range(3)] == [0, 0, 0]

    def test_refuses_past_the_limit_with_seconds_to_wait(self):
        clock = Clock()
        store = InMemorySessionStore(clock=clock)
        for _ in range(3):
            store.record_attempt("u1", 3, 900)
        clock.now += 100
        assert store.record_attempt("u1", 3, 900) == 800

    def test_window_slides(self):
        clock = Clock()
        store = InMemorySessionStore(clock=clock)
        store.record_attempt("u1", 2, 900)
        clock.now += 500
        store.record_attempt("u1", 2, 900)
        clock.now += 401  # the first attempt has left the window
        assert store.record_attempt("u1", 2, 900) == 0
        assert store.record_attempt("u1", 2, 900) > 0

    def test_refused_attempts_do_not_extend_the_wait(self):
        clock = Clock()
        store = InMemorySessionStore(clock=clock)
        store.record_attempt("u1", 1, 900)
        for _ in range(5):
            store.record_attempt("u1", 1, 900)
        clock.now += 900
        assert store.record_attempt("u1", 1, 900) == 0

    def test_subjects_are_counted_separately(self):
        store = InMemorySessionStore(clock=Clock())
        store.record_attempt("u1", 1, 900)
        assert store.record_attempt("u2", 1, 900) == 0

    def test_idle_subjects_are_dropped_when_many(self):
        clock = Clock()
        store = InMemorySessionStore(clock=clock, max_sessions=2)
        for name in ("a", "b", "c"):
            store.record_attempt(name, 5, 60)
        clock.now += 61
        store.record_attempt("d", 5, 60)
        assert set(store._attempts) == {"d"}


class TestAttemptLimitService:
    def test_service_raises_429_past_the_limit(self):
        h = Harness(make_settings(VERIFICATION_MAX_ATTEMPTS=2))
        h.session()
        h.session()
        with pytest.raises(VerificationRateLimitedError) as err:
            h.session()
        assert err.value.status_code == 429
        assert err.value.retry_after_seconds > 0

    def test_endpoint_sends_retry_after(self):
        h = Harness(make_settings(VERIFICATION_MAX_ATTEMPTS=1))
        app.dependency_overrides[get_verification_service] = lambda: h.service
        try:
            with TestClient(app) as client:
                body = {"subject_id": "u1", "language": "en"}
                assert client.post("/api/v1/verification/sessions", json=body).status_code == 200
                second = client.post("/api/v1/verification/sessions", json=body)
            assert second.status_code == 429
            assert int(second.headers["Retry-After"]) > 0
            assert second.json()["status"] is False
        finally:
            app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Redis store (fakeredis speaks the Redis protocol in memory)
# ---------------------------------------------------------------------------


@pytest.fixture
def redis_store():
    clock = Clock()
    return RedisSessionStore(fakeredis.FakeRedis(), clock=clock), clock


class TestRedisStore:
    def test_round_trip(self, redis_store):
        store, _ = redis_store
        created = store.create("u1", "en", CHALLENGE, 180)
        taken = store.consume(created.session_id, "u1")
        assert taken is not None
        assert taken.challenge == CHALLENGE
        assert taken.subject_id == "u1"
        assert taken.language == "en"

    def test_single_use(self, redis_store):
        store, _ = redis_store
        created = store.create("u1", "en", CHALLENGE, 180)
        assert store.consume(created.session_id, "u1") is not None
        assert store.consume(created.session_id, "u1") is None

    def test_wrong_subject_does_not_burn_the_session(self, redis_store):
        store, _ = redis_store
        created = store.create("u1", "en", CHALLENGE, 180)
        with pytest.raises(VerificationSubjectMismatchError):
            store.consume(created.session_id, "someone-else")
        assert store.consume(created.session_id, "u1") is not None

    def test_new_session_replaces_the_subjects_open_one(self, redis_store):
        store, _ = redis_store
        first = store.create("u1", "en", CHALLENGE, 180)
        second = store.create("u1", "en", CHALLENGE, 180)
        assert store.consume(first.session_id, "u1") is None
        assert store.consume(second.session_id, "u1") is not None

    def test_unknown_session(self, redis_store):
        store, _ = redis_store
        assert store.consume("nope", "u1") is None

    def test_expired_session_is_refused(self, redis_store):
        store, clock = redis_store
        created = store.create("u1", "en", CHALLENGE, 180)
        clock.now += 181  # the key's own TTL is real time; the stored expiry is checked too
        assert store.consume(created.session_id, "u1") is None

    def test_session_keys_expire(self, redis_store):
        store, _ = redis_store
        created = store.create("u1", "en", CHALLENGE, 180)
        ttl = store._r.ttl(f"vv:session:{created.session_id}")
        assert 0 < ttl <= 180

    def test_replay_fingerprints(self, redis_store):
        store, _ = redis_store
        assert store.mark_video_seen("abc", 60) is True
        assert store.mark_video_seen("abc", 60) is False
        store.forget_video("abc")
        assert store.mark_video_seen("abc", 60) is True

    def test_attempt_limit(self, redis_store):
        store, _ = redis_store
        assert [store.record_attempt("u1", 2, 900) for _ in range(2)] == [0, 0]
        wait = store.record_attempt("u1", 2, 900)
        assert 0 < wait <= 900
        # A refused attempt is not counted.
        assert int(store._r.get("vv:attempts:u1")) == 2

    def test_two_workers_share_sessions(self):
        server = fakeredis.FakeServer()
        worker_a = RedisSessionStore(fakeredis.FakeRedis(server=server))
        worker_b = RedisSessionStore(fakeredis.FakeRedis(server=server))
        created = worker_a.create("u1", "en", CHALLENGE, 180)
        assert worker_b.consume(created.session_id, "u1") is not None
        assert worker_a.consume(created.session_id, "u1") is None


class TestStoreSelection:
    def test_in_memory_by_default(self):
        assert isinstance(build_session_store(make_settings()), InMemorySessionStore)

    def test_redis_when_configured(self):
        fake = fakeredis.FakeRedis()
        with patch("redis.Redis.from_url", return_value=fake) as from_url:
            store = build_session_store(
                make_settings(VERIFICATION_REDIS_URL="redis://example:6379/0")
            )
        assert isinstance(store, RedisSessionStore)
        from_url.assert_called_once_with("redis://example:6379/0")

    def test_redis_configured_without_the_package(self):
        with (
            patch.dict("sys.modules", {"redis": None}),
            pytest.raises(VerificationUnavailableError, match="redis"),
        ):
            build_session_store(make_settings(VERIFICATION_REDIS_URL="redis://x"))


# ---------------------------------------------------------------------------
# Quiet speech
# ---------------------------------------------------------------------------


def _wav(values: list[int], rate: int = 16000) -> bytes:
    return pcm16_to_wav(array.array("h", values).tobytes(), rate)


def _samples(wav_bytes: bytes) -> list[int]:
    with wave.open(io.BytesIO(wav_bytes)) as w:
        out = array.array("h")
        out.frombytes(w.readframes(w.getnframes()))
    return list(out)


class TestNormalizeWav:
    def test_quiet_audio_is_raised(self):
        quiet = [int(2000 * ((i % 40) / 20 - 1)) for i in range(16000)]
        louder = _samples(normalize_wav(_wav(quiet)))
        assert max(abs(v) for v in louder) > 25000

    def test_gain_is_capped(self):
        whisper = [(5 if i % 2 else -5) for i in range(16000)]
        out = _samples(normalize_wav(_wav(whisper)))
        assert max(abs(v) for v in out) <= 5 * 20

    def test_loud_audio_is_unchanged(self):
        loud = _wav([(30000 if i % 2 else -30000) for i in range(1600)])
        assert normalize_wav(loud) == loud

    def test_silence_is_unchanged(self):
        silent = _wav([0] * 1600)
        assert normalize_wav(silent) == silent

    def test_a_single_click_does_not_block_the_gain(self):
        values = [(800 if i % 2 else -800) for i in range(16000)]
        values[100] = 32767
        out = _samples(normalize_wav(_wav(values)))
        assert abs(out[101]) > 10000

    def test_rate_is_kept(self):
        out = normalize_wav(_wav([100, -100] * 800, rate=8000))
        with wave.open(io.BytesIO(out)) as w:
            assert w.getframerate() == 8000

    def test_not_a_wav_is_returned_as_is(self):
        assert normalize_wav(b"RIFF-fake") == b"RIFF-fake"
        assert normalize_wav(b"") == b""

    def test_stereo_is_returned_as_is(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x01\x00" * 200)
        assert normalize_wav(buf.getvalue()) == buf.getvalue()


class TestSpeechUnclear:
    async def test_no_digits_heard_goes_to_review(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.transcript = ""
        result = await harness.submit(session)
        assert result.decision == Decision.REVIEW
        assert result.checks["spoken_digits"].status == CheckStatus.WARNING
        assert result.checks["spoken_digits"].reason == "speech_unclear"
        assert result.retry_allowed is True

    async def test_words_without_digits_go_to_review(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.transcript = "um hello okay"
        result = await harness.submit(session)
        assert "speech_unclear" in result.reasons

    async def test_wrong_digits_still_reject(self, harness):
        session = harness.session()
        harness.follow(session)
        harness.transcript = "one one one one" if session.challenge.digits[:2] != "11" else "two"
        result = await harness.submit(session)
        assert result.decision == Decision.REJECTED
        assert "wrong_digits" in result.reasons

    async def test_stt_gets_the_normalised_audio(self, harness):
        session = harness.session()
        harness.follow(session)
        quiet = _wav([int(500 * ((i % 40) / 20 - 1)) for i in range(16000)])
        original = harness._decode

        def decode_with_real_wav(*args, **kwargs):
            ctx = original(*args, **kwargs)
            bundle = ctx.__enter__()
            bundle.wav_bytes = quiet
            return _Bundle(bundle)

        harness.service._decode = decode_with_real_wav
        await harness.submit(session)
        sent = harness.stt.transcribe.call_args.args[0]
        assert max(abs(v) for v in _samples(sent)) > max(abs(v) for v in _samples(quiet)) * 5


class _Bundle:
    def __init__(self, bundle):
        self.bundle = bundle

    def __enter__(self):
        return self.bundle

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# Urdu script
# ---------------------------------------------------------------------------


class TestUrduDigits:
    @pytest.mark.parametrize(
        "language,text,expected",
        [
            ("hi", "چار سات دو نو", "4729"),
            ("ur", "ایک، تین، پانچ، آٹھ", "1358"),
            ("ur", "چھ اور سات", "67"),
            ("hi", "چھے", "6"),
            ("ur", "۴۷۲۹", "4729"),
            ("en", "چار سات", "47"),
        ],
    )
    def test_urdu_words(self, language, text, expected):
        assert extract_digits(text, language) == expected

    def test_arabic_is_unaffected(self):
        assert extract_digits("أربعة سبعة اثنان تسعة", "ar") == "4729"
        assert extract_digits("وسبعة", "ar") == "7"

    def test_urdu_session_matches(self):
        heard = extract_digits("چار سات دو نو", "ur")
        assert digits_match("4729", heard, 1)[0] is True

    def test_urdu_is_a_default_language(self):
        assert "ur" in make_settings().verification_languages_list


# ---------------------------------------------------------------------------
# Review evidence
# ---------------------------------------------------------------------------


class TestEvidenceStore:
    def test_save_writes_the_attempt(self, tmp_path):
        store = EvidenceStore(str(tmp_path), ["review"], 7, clock=Clock())
        folder = store.save("sid123", b"video", "webm", b"photo", {"decision": "review"})
        assert (folder / "video.webm").read_bytes() == b"video"
        assert (folder / "reference.img").read_bytes() == b"photo"
        assert json.loads((folder / "result.json").read_text())["decision"] == "review"
        assert folder.name.endswith("_sid123")

    def test_reference_is_optional(self, tmp_path):
        folder = EvidenceStore(str(tmp_path), ["review"], 7).save("s", b"v", "mp4", None, {})
        assert not (folder / "reference.img").exists()

    def test_wanted(self, tmp_path):
        store = EvidenceStore(str(tmp_path), ["review", "rejected"], 7)
        assert store.wanted("review") and store.wanted("rejected")
        assert not store.wanted("approved")

    def test_old_folders_are_purged(self, tmp_path):
        old = tmp_path / "old"
        old.mkdir()
        week_ago = time.time() - 8 * 86400
        os.utime(old, (week_ago, week_ago))
        fresh = tmp_path / "fresh"
        fresh.mkdir()
        assert EvidenceStore(str(tmp_path), ["review"], 7).purge() == 1
        assert not old.exists() and fresh.exists()

    def test_purge_without_a_directory(self, tmp_path):
        assert EvidenceStore(str(tmp_path / "missing"), ["review"], 7).purge() == 0


class TestEvidenceInService:
    def _harness(self, tmp_path, decisions="review"):
        return Harness(
            make_settings(
                VERIFICATION_EVIDENCE_DIR=str(tmp_path),
                VERIFICATION_EVIDENCE_DECISIONS=decisions,
            )
        )

    async def test_review_is_kept_with_what_a_reviewer_needs(self, tmp_path):
        h = self._harness(tmp_path)
        session = h.session()
        h.follow(session)
        h.transcript = ""
        result = await h.submit(session, reference_image=b"photo-bytes")
        assert result.decision == Decision.REVIEW
        assert result.evidence_saved is True
        (folder,) = list(tmp_path.iterdir())
        record = json.loads((folder / "result.json").read_text())
        assert record["decision"] == "review"
        assert record["review"]["expected_digits"] == session.challenge.digits
        assert record["review"]["transcript"] == ""
        assert (folder / "video.webm").read_bytes() == b"video-bytes"

    async def test_approved_is_not_kept_by_default(self, tmp_path):
        h = self._harness(tmp_path)
        session = h.session()
        h.follow(session)
        result = await h.submit(session)
        assert result.decision == Decision.APPROVED
        assert result.evidence_saved is False
        assert list(tmp_path.iterdir()) == []

    async def test_response_never_carries_the_review_fields(self, tmp_path):
        h = self._harness(tmp_path)
        session = h.session()
        h.follow(session)
        h.transcript = ""
        result = await h.submit(session)
        dumped = json.dumps(result.model_dump(mode="json"))
        assert "expected_digits" not in dumped and "transcript" not in dumped

    async def test_a_disk_error_does_not_fail_the_request(self, tmp_path):
        h = self._harness(tmp_path)
        session = h.session()
        h.follow(session)
        h.transcript = ""
        with patch.object(EvidenceStore, "save", side_effect=OSError("disk full")):
            result = await h.submit(session)
        assert result.decision == Decision.REVIEW
        assert result.evidence_saved is False

    async def test_off_by_default(self, harness):
        assert harness.service._evidence is None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _metric(text: str, name: str) -> float:
    total = 0.0
    for line in text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            total += float(line.rsplit(" ", 1)[1])
    return total


class TestMetrics:
    async def test_decisions_and_reasons_are_counted(self, harness):
        before = metrics.render()[0].decode()
        session = harness.session()
        harness.follow(session)
        harness.transcript = ""
        await harness.submit(session)
        after = metrics.render()[0].decode()
        key = 'verification_decisions_total{decision="review"}'
        assert _metric(after, key) == _metric(before, key) + 1
        reason = 'verification_reasons_total{reason="speech_unclear"}'
        assert _metric(after, reason) == _metric(before, reason) + 1
        assert _metric(after, "verification_sessions_created_total") >= 1
        assert _metric(after, "verification_processing_seconds_count") >= 1

    def test_endpoint(self):
        with TestClient(app) as client:
            response = client.get("/metrics")
        assert response.status_code == 200
        assert "verification_decisions_total" in response.text

    def test_endpoint_can_be_switched_off(self):
        app.dependency_overrides[get_settings] = lambda: make_settings(METRICS_ENABLED=False)
        try:
            with TestClient(app) as client:
                assert client.get("/metrics").status_code == 404
        finally:
            app.dependency_overrides.clear()

    def test_refused_requests_are_counted(self):
        before = _metric(metrics.render()[0].decode(), 'verification_errors_total{status="503"}')
        app.dependency_overrides[get_settings] = lambda: make_settings(
            VIDEO_VERIFICATION_ENABLED=False
        )
        try:
            with TestClient(app) as client:
                client.post("/api/v1/verification/sessions", json={"subject_id": "u1"})
        finally:
            app.dependency_overrides.clear()
        after = _metric(metrics.render()[0].decode(), 'verification_errors_total{status="503"}')
        assert after == before + 1

    def test_no_personal_data_in_labels(self):
        text = metrics.render()[0].decode()
        assert "user-1" not in text and "subject" not in text
