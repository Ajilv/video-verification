"""Tests for the signal analysis behind video verification."""

import pytest

from app.modules.verification import signals
from app.modules.verification.models import DetectedMove, FrameObservation, HeadAction
from tests.verification_helpers import Segment, build, segments_for

TURN = 20.0
PITCH = 12.0

L, R, U = HeadAction.TURN_LEFT, HeadAction.TURN_RIGHT, HeadAction.LOOK_UP


class TestHelpers:
    def test_median_and_percentile(self):
        assert signals.median([3, 1, 2]) == 2
        assert signals.median([4, 1, 2, 3]) == 2.5
        assert signals.percentile([1, 2, 3, 4, 5], 0) == 1
        assert signals.percentile([1, 2, 3, 4, 5], 100) == 5

    def test_stdev(self):
        assert signals.stdev([1.0]) == 0.0
        assert signals.stdev([1.0, 3.0]) == pytest.approx(1.0)

    def test_pearson(self):
        assert signals.pearson([1, 2, 3, 4], [2, 4, 6, 8]) == pytest.approx(1.0)
        assert signals.pearson([1, 2, 3, 4], [8, 6, 4, 2]) == pytest.approx(-1.0)
        assert signals.pearson([1, 1, 1], [1, 2, 3]) == 0.0
        assert signals.pearson([1, 2], [1, 2]) == 0.0

    def test_cosine(self):
        assert signals.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
        assert signals.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
        assert signals.cosine_similarity([0, 0], [1, 1]) == 0.0


class TestFacePresence:
    def test_counts(self):
        obs = [FrameObservation(t=0, face_count=c) for c in (1, 1, 0, 2)]
        p = signals.face_presence(obs)
        assert p.single_face_ratio == 0.5
        assert p.no_face_frames == 1
        assert p.multi_face_frames == 1

    def test_empty(self):
        assert signals.face_presence([]).single_face_ratio == 0.0


class TestDetectHeadMoves:
    @pytest.mark.parametrize("actions", [[L, R], [R, L], [U, L], [R, U], [L, R, U]])
    def test_finds_each_requested_move_in_order(self, actions):
        scenario = build(segments_for(actions))
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert [m.action for m in moves] == actions
        assert all(m.peak_degrees >= TURN * 0.6 for m in moves)

    def test_small_movements_are_not_turns(self):
        scenario = build([Segment(1.0), Segment(1.0, yaw=10), Segment(1.0, pitch=6)])
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert moves == []

    def test_baseline_absorbs_a_resting_offset(self):
        # Phone held to one side: the user rests at 15 degrees and turns from there.
        scenario = build([Segment(1.2, yaw=15), Segment(0.8, yaw=50), Segment(0.8, yaw=15)])
        moves, base_yaw, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert base_yaw == pytest.approx(15, abs=2)
        assert [m.action for m in moves] == [L]

    def test_brief_face_loss_does_not_split_a_turn(self):
        scenario = build(
            [
                Segment(1.0),
                Segment(0.4, yaw=40),
                Segment(0.2, faces=0),
                Segment(0.4, yaw=40),
                Segment(0.6),
            ]
        )
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert [m.action for m in moves] == [L]

    def test_long_face_loss_ends_a_move(self):
        scenario = build(
            [
                Segment(1.0),
                Segment(0.4, yaw=40),
                Segment(2.0, faces=0),
                Segment(0.4, yaw=40),
                Segment(0.6),
            ]
        )
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert [m.action for m in moves] == [L, L]

    def test_face_lost_at_far_point_of_turn_is_one_move(self):
        # Review finding: a 0.6 s loss split each turn in two (L, L, R, R),
        # two extras against a cap of one, so an honest user was rejected.
        scenario = build(
            [
                Segment(1.0),
                Segment(0.3, yaw=30),
                Segment(0.6, faces=0),
                Segment(0.3, yaw=30),
                Segment(1.0),
                Segment(0.3, yaw=-30),
                Segment(0.6, faces=0),
                Segment(0.3, yaw=-30),
                Segment(2.0),
            ]
        )
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert [m.action for m in moves] == [L, R]

    def test_fast_turn_seen_for_one_frame_before_the_face_is_lost(self):
        scenario = build([Segment(1.0), Segment(0.1, yaw=30), Segment(0.5, faces=0), Segment(3.0)])
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert [m.action for m in moves] == [L]

    def test_turning_in_the_first_second_keeps_the_resting_pose(self):
        # Review finding: the resting pose came from the first 10 frames, so a
        # user who turned at once had the turn as "rest" and failed.
        scenario = build(
            [
                Segment(0.3),
                Segment(1.2, yaw=30),
                Segment(1.0),
                Segment(1.0, yaw=-30),
                Segment(3.0),
            ]
        )
        moves, base_yaw, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert abs(base_yaw) < 1
        assert [m.action for m in moves] == [L, R]

    def test_look_up_with_a_slight_turn_is_a_look_up(self):
        scenario = build([Segment(1.0), Segment(0.5, yaw=16, pitch=20), Segment(2.0)])
        moves, _, _ = signals.detect_head_moves(scenario.observations, TURN, PITCH)
        assert [m.action for m in moves] == [U]

    def test_single_frame_spike_is_ignored(self):
        obs = [FrameObservation(t=i / 10, face_count=1, yaw=0.0, pitch=0.0) for i in range(20)]
        obs[10].yaw = 45.0
        moves, _, _ = signals.detect_head_moves(obs, TURN, PITCH)
        assert moves == []

    def test_no_measurements(self):
        assert signals.detect_head_moves([FrameObservation(t=0, face_count=0)], TURN, PITCH) == (
            [],
            0.0,
            0.0,
        )


class TestCheckMoveOrder:
    def _moves(self, *actions):
        return [
            DetectedMove(action=a, start=i, end=i + 0.5, peak_degrees=30)
            for i, a in enumerate(actions)
        ]

    def test_exact_order_passes(self):
        result = signals.check_move_order(self._moves(L, R), [L, R], 1)
        assert result.passed and not result.missing and result.extra_moves == 0

    def test_wrong_order_fails(self):
        result = signals.check_move_order(self._moves(R, L), [L, R], 1)
        assert not result.passed
        assert result.missing == [R]

    def test_one_extra_move_tolerated(self):
        assert signals.check_move_order(self._moves(R, L, R), [L, R], 1).passed

    def test_wiggling_every_direction_fails(self):
        # A clip that turns every way contains any order by chance; the cap stops it.
        result = signals.check_move_order(self._moves(L, R, L, R, U, L, R), [L, R], 1)
        assert not result.passed
        assert result.extra_moves > 1

    def test_missing_move_fails(self):
        result = signals.check_move_order(self._moves(L), [L, R], 1)
        assert result.missing == [R]

    def test_prompt_latencies(self):
        moves = self._moves(L, R)
        assert signals.prompt_latencies(moves, [0.0, None]) == [0.0, None]


class TestSpeechActivity:
    def test_detects_speech(self):
        scenario = build(segments_for([L]))
        activity = signals.speech_activity(scenario.samples, scenario.rate)
        assert activity.speech_seconds > 1.5
        assert activity.first_speech is not None
        assert activity.first_speech == pytest.approx(scenario.segment_starts[-2], abs=0.3)

    def test_soft_word_edges_survive_background_noise(self):
        # A single 4x threshold kept 46% of the speech in moderate noise; the
        # two-threshold detector keeps most of it.
        quiet = build(segments_for([L]), noise_level=0.002)
        noisy = build(segments_for([L]), noise_level=0.04)
        clean = signals.speech_activity(quiet.samples, quiet.rate).speech_seconds
        loud = signals.speech_activity(noisy.samples, noisy.rate).speech_seconds
        assert loud >= 0.75 * clean

    def test_steady_noise_alone_is_not_speech(self):
        scenario = build(segments_for([L], speak=False), noise_level=0.05)
        assert signals.speech_activity(scenario.samples, scenario.rate).speech_seconds < 0.2

    def test_silence_is_not_speech(self):
        scenario = build(segments_for([L], speak=False))
        assert signals.speech_activity(scenario.samples, scenario.rate).speech_seconds < 0.2

    def test_no_audio(self):
        activity = signals.speech_activity([], 16000)
        assert activity.speech_seconds == 0.0
        assert activity.first_speech is None

    def test_rms_envelope(self):
        assert signals.rms_envelope([0.5] * 960, 16000, 0.03) == [pytest.approx(0.5)] * 2


class TestLipSync:
    def _run(self, scenario):
        activity = signals.speech_activity(scenario.samples, scenario.rate)
        return signals.lip_sync(
            scenario.frame_times,
            [o.jaw_open for o in scenario.observations],
            scenario.samples,
            scenario.rate,
            activity,
        )

    def test_real_speaker_correlates(self):
        sync = self._run(build(segments_for([L, R])))
        assert sync.correlation > 0.6
        assert sync.mouth_activity > 0.05

    def test_still_mouth_has_no_activity(self):
        sync = self._run(build(segments_for([L, R]), mouth_moves=False))
        assert sync.mouth_activity < 0.01

    def test_small_drift_is_absorbed_by_lag_search(self):
        sync = self._run(build(segments_for([L]), audio_offset=0.1))
        assert sync.correlation > 0.5
        assert sync.lag_frames != 0 or sync.correlation > 0.6

    def test_dubbed_audio_is_found_at_its_offset(self):
        sync = self._run(build(segments_for([L, R]), audio_offset=1.5))
        assert sync.offset_seconds == pytest.approx(1.5, abs=0.2)
        assert sync.offset_gain > 0.15

    def test_in_sync_audio_has_no_offset(self):
        sync = self._run(build(segments_for([L, R])))
        assert abs(sync.offset_seconds) < 0.4 or sync.offset_gain < 0.15

    def test_quiet_mouth_activity_uses_frontal_frames_only(self):
        scenario = build(segments_for([L, R]))
        activity = signals.speech_activity(scenario.samples, scenario.rate)
        jaw = [o.jaw_open for o in scenario.observations]
        # Pretend the head-turn frames jitter wildly; they must be ignored.
        frontal = [abs(o.yaw or 0) < 8 for o in scenario.observations]
        noisy = [
            j + (0.3 if not f else 0.0) * (k % 2)
            for k, (j, f) in enumerate(zip(jaw, frontal, strict=True))
        ]
        sync = signals.lip_sync(
            scenario.frame_times, noisy, scenario.samples, scenario.rate, activity, frontal=frontal
        )
        assert sync.quiet_mouth_activity < 0.02

    def test_no_speech_returns_zero(self):
        sync = self._run(build(segments_for([L], speak=False), silent=True))
        assert sync.correlation == 0.0 and sync.frames_used == 0

    def test_too_few_frames(self):
        activity = signals.SpeechActivity(1.0, 0.0, 1.0, 0.0, 0.01, [True] * 30, 0.03)
        sync = signals.lip_sync([0.0, 0.1], [0.1, 0.2], [0.1] * 3200, 16000, activity)
        assert sync.frames_used < 5


class TestIdentity:
    def test_consistent_faces(self):
        emb = [[1.0, 0.0, 0.1], [0.98, 0.05, 0.1], [0.99, 0.0, 0.12]]
        result = signals.identity_consistency(emb)
        assert result.samples == 3
        assert result.min_similarity > 0.95

    def test_face_swap_midway_is_caught(self):
        emb = [[1.0, 0.0, 0.0], [1.0, 0.02, 0.0], [0.0, 1.0, 0.0]]
        assert signals.identity_consistency(emb).min_similarity < 0.1

    def test_single_sample(self):
        result = signals.identity_consistency([[1.0, 0.0]])
        assert result.samples == 1 and result.min_similarity == 1.0

    def test_best_reference_similarity(self):
        assert signals.best_reference_similarity([[1, 0], [0, 1]], [0, 1]) == pytest.approx(1.0)
        assert signals.best_reference_similarity([], [0, 1]) == 0.0

    def test_pick_frontal_frames_spreads_over_time(self):
        scenario = build(segments_for([L, R]))
        picks = signals.pick_frontal_frames(scenario.observations, 0.0, 0.0, limit=5)
        assert len(picks) == 5
        assert picks == sorted(picks)
        assert all(abs(scenario.observations[i].yaw or 0) <= 10 for i in picks)

    def test_pick_frontal_frames_returns_all_when_few(self):
        obs = [FrameObservation(t=0, face_count=1, yaw=0.0, pitch=0.0)]
        assert signals.pick_frontal_frames(obs, 0.0, 0.0) == [0]
