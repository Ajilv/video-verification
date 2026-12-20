"""Unit tests for the pure parts of video verification: challenge, digits, store, decision."""

import random

import pytest

from app.common.exceptions import VerificationBusyError, VerificationSubjectMismatchError
from app.modules.verification.challenge import ACTION_POOL, challenge_steps, generate_challenge
from app.modules.verification.decision import decide
from app.modules.verification.digits import digits_match, edit_distance, extract_digits
from app.modules.verification.models import (
    Challenge,
    CheckResult,
    CheckStatus,
    Decision,
    HeadAction,
)
from app.modules.verification.store import InMemorySessionStore

# ---------------------------------------------------------------------------
# Challenge
# ---------------------------------------------------------------------------


class TestGenerateChallenge:
    def test_actions_are_distinct_and_from_the_pool(self):
        for _ in range(200):
            challenge = generate_challenge(2, 4)
            assert len(challenge.actions) == 2
            assert len(set(challenge.actions)) == 2
            assert all(a in ACTION_POOL for a in challenge.actions)

    def test_digits_have_requested_length_and_are_numeric(self):
        challenge = generate_challenge(1, 6)
        assert len(challenge.digits) == 6
        assert challenge.digits.isdigit()

    def test_never_three_identical_digits_in_a_row(self):
        rng = random.Random(7)
        for _ in range(500):
            digits = generate_challenge(1, 8, rng=rng).digits  # type: ignore[arg-type]
            assert not any(
                digits[i] == digits[i + 1] == digits[i + 2] for i in range(len(digits) - 2)
            )

    def test_challenges_vary(self):
        seen = {generate_challenge(2, 4).digits for _ in range(50)}
        assert len(seen) > 40

    @pytest.mark.parametrize("actions,digits", [(0, 4), (4, 4), (2, 2), (2, 9)])
    def test_rejects_out_of_range_counts(self, actions, digits):
        with pytest.raises(ValueError):
            generate_challenge(actions, digits)

    def test_steps_list_each_action_then_the_digits(self):
        challenge = Challenge(actions=[HeadAction.TURN_RIGHT, HeadAction.LOOK_UP], digits="4729")
        steps = challenge_steps(challenge)
        assert [s.type for s in steps] == ["head_action", "head_action", "speak_digits"]
        assert steps[0].action == HeadAction.TURN_RIGHT
        assert "your right" in steps[0].instruction
        assert steps[2].digits == "4729"
        assert "4 - 7 - 2 - 9" in steps[2].instruction
        assert "one at a time" in steps[2].instruction


# ---------------------------------------------------------------------------
# Digits
# ---------------------------------------------------------------------------


class TestExtractDigits:
    @pytest.mark.parametrize(
        "transcript,language,expected",
        [
            ("4 7 2 9", "en", "4729"),
            ("4729.", "en", "4729"),
            ("Four, seven, two, nine.", "en", "4729"),
            ("forty-seven twenty-nine", "en", "4729"),
            ("forty seven twenty", "en", "4720"),
            ("double five three oh", "en", "5530"),
            ("Double 948", "en", "9948"),
            ("triple 12", "en", "1112"),
            ("4,729", "en", "4729"),
            ("My code is 6146.", "en", "6146"),
            ("8, 9, um, 5, 9.", "en", "8959"),
            ("46-11.", "en", "4611"),
            ("triple one", "en", "111"),
            ("twelve", "en", "12"),
            ("um four and seven", "en", "47"),
            ("cuatro siete dos nueve", "es", "4729"),
            ("quatre sept deux neuf", "fr", "4729"),
            ("vier sieben zwei neun", "de", "4729"),
            ("fünf", "de", "5"),
            ("quattro sette due nove", "it", "4729"),
            ("quatro sete dois nove", "pt", "4729"),
            ("três", "pt", "3"),
            ("четыре семь два девять", "ru", "4729"),
            ("أربعة سبعة اثنان تسعة", "ar", "4729"),
            ("٤٧٢٩", "ar", "4729"),
            ("۴۷۲۹", "ar", "4729"),
            ("चार सात दो नौ", "hi", "4729"),
            ("पाँच छह", "hi", "56"),
            ("४७२९", "hi", "4729"),
            ("char saat do nau", "hi", "4729"),
            ("四七二九", "zh", "4729"),
            ("", "en", ""),
            ("hello there", "en", ""),
        ],
    )
    def test_reads_digits_in_many_forms(self, transcript, language, expected):
        assert extract_digits(transcript, language) == expected

    def test_english_answer_in_a_non_english_session(self):
        assert extract_digits("four seven two nine", "ar") == "4729"

    def test_english_homophones_ignored_outside_english(self):
        # "to" and "for" are digits only when the session is English.
        assert extract_digits("for two", "ar") == "2"
        assert extract_digits("for two", "en") == "42"

    def test_latin_words_of_other_languages_do_not_leak_into_english(self):
        # "do" is Hindi for two, but an English session must not read it as a digit.
        assert extract_digits("I do", "en") == ""

    def test_non_latin_words_fall_back_across_languages(self):
        assert extract_digits("चार सात", "en") == "47"

    def test_language_none_uses_every_table(self):
        assert extract_digits("four", None) == "4"


class TestDigitsMatch:
    def test_edit_distance(self):
        assert edit_distance("4729", "4729") == 0
        assert edit_distance("4729", "479") == 1
        assert edit_distance("4729", "4728") == 1
        assert edit_distance("", "12") == 2
        assert edit_distance("12", "") == 2
        assert edit_distance("1234", "4321") == 4

    def test_exact_match(self):
        assert digits_match("4729", "4729", 1) == (True, 0)

    def test_one_slip_allowed_on_four_digits(self):
        assert digits_match("4729", "4728", 1) == (True, 1)

    def test_two_slips_rejected(self):
        assert digits_match("4729", "4718", 1) == (False, 2)

    def test_short_codes_must_be_exact(self):
        assert digits_match("472", "473", 1) == (False, 1)

    def test_nothing_heard_never_matches(self):
        matched, _ = digits_match("4729", "", 5)
        assert matched is False

    @pytest.mark.parametrize(
        "transcript",
        [
            "I'm going to read the numbers for you: 4 7 2 9",  # "to", "for" -> 2, 4
            "4729. 4729.",  # said twice
            "Oh, 4 7 2 9. Oh sorry",  # hesitation zeros; challenges have no 0
        ],
    )
    def test_words_around_the_code_do_not_reject(self, transcript):
        assert digits_match("4729", extract_digits(transcript, "en"), 1)[0] is True

    @pytest.mark.parametrize(
        "transcript", ["0123456789", "1 2 3 4 5 6 7 8 9", "Thank you for watching."]
    )
    def test_reciting_every_digit_still_fails(self, transcript):
        assert digits_match("4729", extract_digits(transcript, "en"), 1)[0] is False

    def test_zeros_count_when_the_code_has_one(self):
        assert digits_match("4029", "4029", 1) == (True, 0)
        assert digits_match("4029", "429", 1) == (True, 1)


class TestArabicSpellings:
    @pytest.mark.parametrize(
        "transcript",
        [
            "أربعة وسبعة واثنان وتسعة",  # "and" joined to each word
            "اربعه سبعه اثنين تسعه",  # ه for ة, no hamza
            "أَرْبَعَة سبعة اثنان تسعة",  # with vowel marks
        ],
    )
    def test_common_written_forms(self, transcript):
        assert extract_digits(transcript, "ar") == "4729"


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class TestInMemorySessionStore:
    def _challenge(self) -> Challenge:
        return Challenge(actions=[HeadAction.TURN_LEFT], digits="1234")

    def test_consume_is_single_use(self):
        store = InMemorySessionStore(clock=FakeClock())
        session = store.create("user-1", "en", self._challenge(), 60)
        assert store.consume(session.session_id, "user-1") is not None
        assert store.consume(session.session_id, "user-1") is None

    def test_expired_session_cannot_be_consumed(self):
        clock = FakeClock()
        store = InMemorySessionStore(clock=clock)
        session = store.create("user-1", "en", self._challenge(), 60)
        clock.now += 61
        assert store.consume(session.session_id, "user-1") is None

    def test_unknown_session(self):
        assert InMemorySessionStore().consume("nope", "user-1") is None

    def test_wrong_subject_leaves_the_session(self):
        store = InMemorySessionStore(clock=FakeClock())
        session = store.create("user-1", "en", self._challenge(), 60)
        with pytest.raises(VerificationSubjectMismatchError):
            store.consume(session.session_id, "user-2")
        assert store.consume(session.session_id, "user-1") is not None

    def test_one_open_session_per_subject(self):
        store = InMemorySessionStore(clock=FakeClock())
        first = store.create("user-1", "en", self._challenge(), 60)
        second = store.create("user-1", "en", self._challenge(), 60)
        other = store.create("user-2", "en", self._challenge(), 60)
        assert store.consume(first.session_id, "user-1") is None
        assert store.consume(second.session_id, "user-1") is not None
        assert store.consume(other.session_id, "user-2") is not None

    def test_session_ids_are_unguessable(self):
        store = InMemorySessionStore()
        ids = {store.create("u", "en", self._challenge(), 60).session_id for _ in range(100)}
        assert len(ids) == 100
        assert all(len(i) >= 32 for i in ids)

    def test_expired_sessions_are_purged_on_create(self):
        clock = FakeClock()
        store = InMemorySessionStore(clock=clock, max_sessions=2)
        store.create("u1", "en", self._challenge(), 10)
        store.create("u2", "en", self._challenge(), 10)
        clock.now += 11
        store.create("u3", "en", self._challenge(), 10)  # would overflow without the purge

    def test_store_full_raises(self):
        store = InMemorySessionStore(clock=FakeClock(), max_sessions=1)
        store.create("u1", "en", self._challenge(), 10)
        with pytest.raises(VerificationBusyError) as exc:
            store.create("u2", "en", self._challenge(), 10)
        assert exc.value.status_code == 503

    def test_video_fingerprint_seen_once(self):
        clock = FakeClock()
        store = InMemorySessionStore(clock=clock)
        assert store.mark_video_seen("abc", 100) is True
        assert store.mark_video_seen("abc", 100) is False
        clock.now += 101
        assert store.mark_video_seen("abc", 100) is True

    def test_fingerprints_are_capped_oldest_first(self):
        store = InMemorySessionStore(clock=FakeClock(), max_fingerprints=2)
        for fp in ("a", "b", "c"):
            assert store.mark_video_seen(fp, 100)
        assert store.mark_video_seen("a", 100) is True  # evicted
        assert store.mark_video_seen("c", 100) is False

    def test_forget_video(self):
        store = InMemorySessionStore(clock=FakeClock())
        store.mark_video_seen("a", 100)
        store.forget_video("a")
        assert store.mark_video_seen("a", 100) is True


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


def _check(status: CheckStatus, reason: str | None = None) -> CheckResult:
    return CheckResult(status=status, reason=reason)


class TestDecide:
    def test_all_passed_is_approved(self):
        decision, reasons, retry = decide(
            {"a": _check(CheckStatus.PASSED), "b": _check(CheckStatus.SKIPPED, "x")}
        )
        assert decision == Decision.APPROVED
        assert reasons == []
        assert retry is False

    def test_warning_goes_to_review(self):
        decision, reasons, retry = decide(
            {"a": _check(CheckStatus.PASSED), "b": _check(CheckStatus.WARNING, "lip_sync_weak")}
        )
        assert decision == Decision.REVIEW
        assert reasons == ["lip_sync_weak"]
        assert retry is True

    def test_failure_rejects_and_allows_retry_for_recording_problems(self):
        decision, reasons, retry = decide(
            {
                "a": _check(CheckStatus.FAILED, "no_speech"),
                "b": _check(CheckStatus.WARNING, "lip_sync_weak"),
            }
        )
        assert decision == Decision.REJECTED
        assert reasons == ["no_speech"]
        assert retry is True

    @pytest.mark.parametrize("reason", ["face_mismatch", "identity_changed"])
    def test_identity_failures_do_not_invite_a_retry(self, reason):
        _, _, retry = decide({"a": _check(CheckStatus.FAILED, reason)})
        assert retry is False

    def test_someone_else_in_frame_may_retry(self):
        _, _, retry = decide({"a": _check(CheckStatus.FAILED, "multiple_faces")})
        assert retry is True

    def test_reason_falls_back_to_check_name(self):
        _, reasons, _ = decide({"media": _check(CheckStatus.FAILED)})
        assert reasons == ["media"]
