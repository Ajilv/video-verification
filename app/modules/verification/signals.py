"""Pure-Python analysis of face and audio signals.

Nothing here touches a model, a file or a camera: every function takes plain
numbers measured elsewhere (``vision.py``, ``media.py``) and returns plain
numbers. That keeps the rules that decide an outcome readable and fully
unit-testable without the optional vision dependencies.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.modules.verification.models import DetectedMove, FrameObservation, HeadAction

# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def median(values: Sequence[float]) -> float:
    """Median of a non-empty sequence."""
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile of a non-empty sequence (``pct`` in 0..100)."""
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[k]


def stdev(values: Sequence[float]) -> float:
    """Population standard deviation; 0 for fewer than two values."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation of two equal-length sequences; 0 when undefined."""
    n = len(a)
    if n < 3 or n != len(b):
        return 0.0
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 1e-12 or vb <= 1e-12:
        return 0.0
    return cov / math.sqrt(va * vb)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0 when either is all zeros."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Face presence
# ---------------------------------------------------------------------------


@dataclass
class FacePresence:
    """How consistently exactly one face was visible."""

    frames: int
    single_face_ratio: float
    no_face_frames: int
    multi_face_frames: int


def face_presence(
    observations: Sequence[FrameObservation],
    excused: Sequence[tuple[float, float]] = (),
) -> FacePresence:
    """Count frames with zero, one and several faces.

    Args:
        observations: Per-frame measurements.
        excused: Time spans, such as the far point of a head turn, where a
            lost face is expected; faceless frames inside them are left out.

    Returns:
        The counts and the share of frames with exactly one face.
    """
    observations = [
        o
        for o in observations
        if not (o.face_count == 0 and any(a <= o.t <= b for a, b in excused))
    ]
    total = len(observations)
    single = sum(1 for o in observations if o.face_count == 1)
    none = sum(1 for o in observations if o.face_count == 0)
    multi = sum(1 for o in observations if o.face_count > 1)
    return FacePresence(
        frames=total,
        single_face_ratio=(single / total) if total else 0.0,
        no_face_frames=none,
        multi_face_frames=multi,
    )


# ---------------------------------------------------------------------------
# Head movements
# ---------------------------------------------------------------------------


def _classify(
    dy: float, dp: float, turn_threshold: float, pitch_threshold: float
) -> HeadAction | None:
    # Whichever axis is further past its own threshold wins, so a look-up
    # with a slight turn is still a look-up and a turn with a slight nod is
    # still a turn.
    turn = abs(dy) / turn_threshold
    up = dp / pitch_threshold
    if turn >= 1.0 and turn >= up:
        return HeadAction.TURN_LEFT if dy > 0 else HeadAction.TURN_RIGHT
    if up >= 1.0:
        return HeadAction.LOOK_UP
    return None


def detect_head_moves(
    observations: Sequence[FrameObservation],
    turn_threshold: float,
    pitch_threshold: float,
    min_frames: int = 2,
    max_gap_frames: int = 3,
    max_turn_loss_frames: int = 15,
) -> tuple[list[DetectedMove], float, float]:
    """Find distinct head movements away from the user's resting pose.

    The resting pose is the median over every measured frame. Users spend
    most of a clip facing the camera (between moves and while reading the
    digits), and opposite turns cancel, so the median is the resting pose
    even for someone who starts turning in the first second or holds the
    phone slightly to one side. A movement must last ``min_frames`` frames.
    The face detector often loses a face at the far point of a turn; frames
    lost straight after a turn count as part of it (up to
    ``max_turn_loss_frames``), so the turn is neither split in two nor
    dropped for being too short.

    Args:
        observations: Per-frame measurements, in time order.
        turn_threshold: Degrees of yaw from rest that count as a turn.
        pitch_threshold: Degrees of upward pitch from rest that count as looking up.
        min_frames: Minimum frames a movement must last.
        max_gap_frames: Faceless frames tolerated inside a look-up.
        max_turn_loss_frames: Faceless frames tolerated inside a turn.

    Returns:
        ``(moves, baseline_yaw, baseline_pitch)``.
    """
    measured = [o for o in observations if o.yaw is not None and o.pitch is not None]
    if not measured:
        return [], 0.0, 0.0
    base_yaw = median([o.yaw for o in measured if o.yaw is not None])
    base_pitch = median([o.pitch for o in measured if o.pitch is not None])
    turns = (HeadAction.TURN_LEFT, HeadAction.TURN_RIGHT)

    moves: list[DetectedMove] = []
    current: HeadAction | None = None
    start = end = 0.0
    peak = 0.0
    run = 0
    gap = 0

    def close() -> None:
        if current is not None and run >= min_frames:
            moves.append(
                DetectedMove(action=current, start=start, end=end, peak_degrees=round(peak, 1))
            )

    lost_at: list[float] = []
    for obs in observations:
        if obs.yaw is None or obs.pitch is None:
            if current is not None:
                gap += 1
                lost_at.append(obs.t)
                if gap > (max_turn_loss_frames if current in turns else max_gap_frames):
                    close()
                    current, run, gap = None, 0, 0
                    lost_at = []
            continue
        if gap and current in turns:
            # The face was lost at the far point of the turn: those frames
            # were still turned.
            run += gap
            end = lost_at[-1]
        gap = 0
        lost_at = []
        dy = obs.yaw - base_yaw
        dp = obs.pitch - base_pitch
        label = _classify(dy, dp, turn_threshold, pitch_threshold)
        magnitude = abs(dy) if label in (HeadAction.TURN_LEFT, HeadAction.TURN_RIGHT) else dp
        if label is not None and label == current:
            run += 1
            end = obs.t
            peak = max(peak, magnitude)
        else:
            close()
            current = label
            run = 1 if label is not None else 0
            start = end = obs.t
            peak = magnitude if label is not None else 0.0
    if gap and current in turns:
        run += gap
        end = lost_at[-1]
    close()

    # Merge back-to-back runs of the same movement split by a wobble at the threshold.
    merged: list[DetectedMove] = []
    for move in moves:
        if merged and merged[-1].action == move.action and move.start - merged[-1].end <= 0.5:
            merged[-1].end = move.end
            merged[-1].peak_degrees = max(merged[-1].peak_degrees, move.peak_degrees)
        else:
            merged.append(move)
    return merged, base_yaw, base_pitch


@dataclass
class OrderCheck:
    """Whether the requested movements happened, in order."""

    passed: bool
    matched: list[DetectedMove]
    missing: list[HeadAction]
    extra_moves: int


def check_move_order(
    moves: Sequence[DetectedMove], expected: Sequence[HeadAction], max_extra: int
) -> OrderCheck:
    """Check the requested movements appear in the requested order.

    The detected sequence must contain the expected one as an ordered
    subsequence, with at most ``max_extra`` movements that were not asked for.
    The cap matters: a video that simply turns every way several times would
    otherwise contain any requested order by chance.

    Args:
        moves: Movements found in the video.
        expected: Movements the challenge asked for, in order.
        max_extra: How many unrequested movements are tolerated.

    Returns:
        The result, with the matched movements and anything missing.
    """
    matched: list[DetectedMove] = []
    index = 0
    for move in moves:
        if index < len(expected) and move.action == expected[index]:
            matched.append(move)
            index += 1
    missing = list(expected[index:])
    extra = len(moves) - len(matched)
    return OrderCheck(
        passed=not missing and extra <= max_extra,
        matched=matched,
        missing=missing,
        extra_moves=extra,
    )


def prompt_latencies(
    matched: Sequence[DetectedMove], shown_at: Sequence[float | None]
) -> list[float | None]:
    """Seconds between each prompt appearing and the movement starting.

    Args:
        matched: Movements matched to the challenge, in order.
        shown_at: When each matching prompt was shown, or None when unknown.

    Returns:
        One latency per matched movement, None where the prompt time is unknown.
    """
    out: list[float | None] = []
    for move, shown in zip(matched, shown_at, strict=False):
        out.append(None if shown is None else round(move.start - shown, 2))
    return out


# ---------------------------------------------------------------------------
# Audio: speech presence
# ---------------------------------------------------------------------------


def rms_envelope(samples: Sequence[float], rate: int, window: float = 0.03) -> list[float]:
    """Root-mean-square loudness in consecutive windows.

    Args:
        samples: Mono samples in -1..1.
        rate: Samples per second.
        window: Window length in seconds.

    Returns:
        One RMS value per window.
    """
    size = max(1, int(rate * window))
    out = []
    for i in range(0, len(samples) - size + 1, size):
        chunk = samples[i : i + size]
        out.append(math.sqrt(sum(s * s for s in chunk) / size))
    return out


@dataclass
class SpeechActivity:
    """Where the audio is loud enough to be speech."""

    speech_seconds: float
    first_speech: float | None
    last_speech: float | None
    noise_floor: float
    threshold: float
    mask: list[bool]
    window: float


def speech_activity(
    samples: Sequence[float],
    rate: int,
    window: float = 0.03,
    min_level: float = 0.01,
    high_ratio: float = 3.0,
    low_ratio: float = 1.5,
    max_gap: float = 0.2,
) -> SpeechActivity:
    """Mark the stretches of audio that are speech rather than background.

    Two thresholds, both relative to the quiet floor (20th percentile of
    window loudness). A window ``high_ratio`` times the floor is certainly
    voice and seeds a region; the region then grows through neighbouring
    windows above ``low_ratio`` times the floor, which keeps the soft starts
    and ends of words. Pauses up to ``max_gap`` between voiced stretches are
    bridged. Nothing quieter than ``min_level`` ever counts, so a silent clip
    is not read as speech.

    Tuned on 40 recorded digit codes mixed with room noise: a single 4x
    threshold kept only 46% of the speech at moderate noise (one recording
    measured 16%), which rejected clear answers as "no speech"; this keeps
    97% on average and at least 75% of every recording, and still reads
    stepped background noise as zero speech.

    Args:
        samples: Mono samples in -1..1.
        rate: Samples per second.
        window: Window length in seconds.
        min_level: Absolute minimum RMS that can count as speech.
        high_ratio: Multiple of the floor that certainly is voice.
        low_ratio: Multiple of the floor a voiced region may extend through.
        max_gap: Longest pause, in seconds, bridged inside speech.

    Returns:
        How much speech there is and where.
    """
    env = rms_envelope(samples, rate, window)
    if not env:
        return SpeechActivity(0.0, None, None, 0.0, min_level, [], window)
    floor = percentile(env, 20)
    high = max(min_level, floor * high_ratio)
    low = max(min_level * 0.6, floor * low_ratio)
    mask = [v >= high for v in env]

    # Grow each voiced region outwards through windows above the low threshold.
    for i in range(1, len(env)):
        if not mask[i] and mask[i - 1] and env[i] >= low:
            mask[i] = True
    for i in range(len(env) - 2, -1, -1):
        if not mask[i] and mask[i + 1] and env[i] >= low:
            mask[i] = True

    # Bridge short pauses between words.
    gap_windows = int(max_gap / window)
    voiced = [i for i, m in enumerate(mask) if m]
    for a, b in zip(voiced, voiced[1:], strict=False):
        if 1 < b - a <= gap_windows + 1:
            for k in range(a + 1, b):
                mask[k] = True

    voiced = [i for i, m in enumerate(mask) if m]
    return SpeechActivity(
        speech_seconds=round(len(voiced) * window, 2),
        first_speech=round(voiced[0] * window, 2) if voiced else None,
        last_speech=round((voiced[-1] + 1) * window, 2) if voiced else None,
        noise_floor=round(floor, 5),
        threshold=round(high, 5),
        mask=mask,
        window=window,
    )


def speech_seconds_before(activity: SpeechActivity, t: float) -> float:
    """Seconds of detected speech that started before time ``t``.

    Args:
        activity: Speech activity from :func:`speech_activity`.
        t: Time in seconds.

    Returns:
        Seconds of speech before ``t``.
    """
    windows = min(len(activity.mask), max(0, int(t / activity.window)))
    return round(sum(1 for m in activity.mask[:windows] if m) * activity.window, 2)


# ---------------------------------------------------------------------------
# Lip sync: does the mouth move with the voice?
# ---------------------------------------------------------------------------


@dataclass
class LipSync:
    """How well mouth opening follows the loudness of the voice."""

    correlation: float
    lag_frames: int
    mouth_activity: float
    frames_used: int
    quiet_mouth_activity: float = 0.0
    offset_seconds: float = 0.0
    offset_gain: float = 0.0


def frame_loudness(
    frame_times: Sequence[float], samples: Sequence[float], rate: int
) -> list[float]:
    """Audio loudness (RMS) in each video frame's own time slot.

    Args:
        frame_times: Timestamp of each frame, evenly spaced.
        samples: Mono audio samples in -1..1.
        rate: Audio sample rate.

    Returns:
        One loudness value per frame.
    """
    step = frame_times[1] - frame_times[0] if len(frame_times) > 1 else 0.1
    loud: list[float] = []
    for t in frame_times:
        a = max(0, int((t - step / 2) * rate))
        b = min(len(samples), int((t + step / 2) * rate))
        chunk = samples[a:b]
        loud.append(math.sqrt(sum(s * s for s in chunk) / len(chunk)) if chunk else 0.0)
    return loud


def lip_sync(
    frame_times: Sequence[float],
    jaw_open: Sequence[float | None],
    samples: Sequence[float],
    rate: int,
    activity: SpeechActivity,
    max_lag_frames: int = 2,
    frontal: Sequence[bool] | None = None,
) -> LipSync:
    """Correlate mouth opening with voice loudness around the spoken part.

    Each video frame gets the audio loudness of its own time slot. The two
    series are compared over the span where speech was heard (plus a short
    margin), at small time offsets to allow for audio/video drift, and the best
    correlation is kept. A face that does not move its mouth while a voice is
    heard — a photo, a mask, a dubbed clip — scores near zero.

    Args:
        frame_times: Timestamp of each analysed frame, in seconds.
        jaw_open: Mouth opening per frame (0..1), None where no face was found.
        samples: Mono audio samples in -1..1.
        rate: Audio sample rate.
        activity: Speech activity from :func:`speech_activity`.
        max_lag_frames: Largest frame offset tried in each direction.
        frontal: Per frame, whether the head faces the camera. Mouth movement
            while silent is measured on these frames only, since turning the
            head makes the mouth reading jitter for everyone.

    Returns:
        The best correlation, the offset it was found at, and how much the
        mouth moved while speaking.
    """
    if activity.first_speech is None or activity.last_speech is None or len(frame_times) < 2:
        return LipSync(0.0, 0, 0.0, 0)

    step = frame_times[1] - frame_times[0] if len(frame_times) > 1 else 0.1
    lo = activity.first_speech - 0.5
    hi = activity.last_speech + 0.5

    loud = frame_loudness(frame_times, samples, rate)

    idx = [i for i, t in enumerate(frame_times) if lo <= t <= hi and jaw_open[i] is not None]
    if len(idx) < 5:
        return LipSync(0.0, 0, 0.0, len(idx))

    # Mouth movement over the whole spoken span, pauses included: a mouth
    # reading digits one at a time opens on each and closes between them, and
    # the closures are where most of the movement is. Measured on frames
    # facing the camera when there are enough, to match the silent measure.
    span = [i for i in idx if frontal is None or frontal[i]]
    if len(span) < 5:
        span = idx
    mouth_activity = stdev([jaw_open[i] or 0.0 for i in span])

    best, best_lag = -1.0, 0
    for lag in range(-max_lag_frames, max_lag_frames + 1):
        pairs = [(jaw_open[i] or 0.0, loud[i + lag]) for i in idx if 0 <= i + lag < len(loud)]
        if len(pairs) < 5:
            continue
        r = pearson([p[0] for p in pairs], [p[1] for p in pairs])
        if r > best:
            best, best_lag = r, lag
    # Mouth movement while silent: a photo or mask jitters as much while
    # "speaking" as while quiet (head movement, compression), a real mouth
    # moves mostly while speaking.
    quiet = [
        jaw_open[i] or 0.0
        for i, t in enumerate(frame_times)
        if jaw_open[i] is not None and not (lo <= t <= hi) and (frontal is None or frontal[i])
    ]
    quiet_activity = stdev(quiet) if len(quiet) >= 5 else 0.0

    # Wide offset search over the whole clip: a voice dubbed or spliced in
    # late lines up best with the mouth far from zero lag.
    near = max(best, 0.0)
    wide_best, wide_lag = near, best_lag
    max_wide = int(2.0 / step) if step > 0 else 0
    all_idx = [i for i in range(len(frame_times)) if jaw_open[i] is not None]
    for lag in range(-max_wide, max_wide + 1):
        if abs(lag) <= max_lag_frames:
            continue
        pairs = [(jaw_open[i] or 0.0, loud[i + lag]) for i in all_idx if 0 <= i + lag < len(loud)]
        if len(pairs) < 10:
            continue
        r = pearson([p[0] for p in pairs], [p[1] for p in pairs])
        if r > wide_best:
            wide_best, wide_lag = r, lag
    return LipSync(
        correlation=round(max(best, 0.0) if best > -1 else 0.0, 3),
        lag_frames=best_lag,
        mouth_activity=round(mouth_activity, 4),
        frames_used=len(idx),
        quiet_mouth_activity=round(quiet_activity, 4),
        offset_seconds=round(wide_lag * step, 2),
        offset_gain=round(wide_best - near, 3),
    )


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


@dataclass
class IdentityConsistency:
    """Whether every sampled face belongs to the same person."""

    samples: int
    min_similarity: float
    mean_similarity: float
    medoid_index: int


def identity_consistency(embeddings: Sequence[Sequence[float]]) -> IdentityConsistency:
    """Compare every sampled face against the most typical one (the medoid).

    Args:
        embeddings: Face embeddings sampled across the video.

    Returns:
        The weakest and average similarity to the medoid. With fewer than two
        samples there is nothing to compare and both are reported as 1.0.
    """
    n = len(embeddings)
    if n < 2:
        return IdentityConsistency(n, 1.0, 1.0, 0)
    sims = [[cosine_similarity(embeddings[i], embeddings[j]) for j in range(n)] for i in range(n)]
    medoid = max(range(n), key=lambda i: sum(sims[i]))
    others = [sims[medoid][j] for j in range(n) if j != medoid]
    return IdentityConsistency(
        samples=n,
        min_similarity=round(min(others), 4),
        mean_similarity=round(sum(others) / len(others), 4),
        medoid_index=medoid,
    )


def best_reference_similarity(
    embeddings: Sequence[Sequence[float]], reference: Sequence[float]
) -> float:
    """Highest similarity between any sampled face and the reference photo.

    Args:
        embeddings: Face embeddings sampled from the video.
        reference: Embedding of the profile or ID photo.

    Returns:
        The best cosine similarity, 0 when there are no samples.
    """
    if not embeddings:
        return 0.0
    return round(max(cosine_similarity(e, reference) for e in embeddings), 4)


def pick_frontal_frames(
    observations: Sequence[FrameObservation], base_yaw: float, base_pitch: float, limit: int = 5
) -> list[int]:
    """Choose frames where the face looks straight at the camera, spread over time.

    Args:
        observations: Per-frame measurements.
        base_yaw: Resting yaw from :func:`detect_head_moves`.
        base_pitch: Resting pitch from :func:`detect_head_moves`.
        limit: Maximum frames to return.

    Returns:
        Indices into ``observations``, in time order.
    """
    frontal = [
        i
        for i, o in enumerate(observations)
        if o.face_count == 1
        and o.yaw is not None
        and o.pitch is not None
        and abs(o.yaw - base_yaw) <= 10
        and abs(o.pitch - base_pitch) <= 10
    ]
    if len(frontal) <= limit:
        return frontal
    if limit <= 1:
        return frontal[len(frontal) // 2 : len(frontal) // 2 + 1] if limit == 1 else []
    stride = (len(frontal) - 1) / (limit - 1)
    return [frontal[round(k * stride)] for k in range(limit)]
