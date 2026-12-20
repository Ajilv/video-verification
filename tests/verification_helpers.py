"""Synthetic video-verification scenarios for tests.

Builds per-frame face measurements and matching audio for a user who follows
(or fails to follow) a challenge, without any camera, model or file.
"""

import math
import random
from dataclasses import dataclass, field

from app.modules.verification.models import FrameObservation, HeadAction

FPS = 10
AUDIO_RATE = 16_000


@dataclass
class Segment:
    """A stretch of the recording."""

    seconds: float
    yaw: float = 0.0
    pitch: float = 0.0
    speaking: bool = False
    faces: int = 1


@dataclass
class Scenario:
    """Frames and audio for one synthetic attempt."""

    observations: list[FrameObservation]
    frame_times: list[float]
    samples: list[float]
    rate: int = AUDIO_RATE
    segment_starts: list[float] = field(default_factory=list)


_POSES = {
    HeadAction.TURN_LEFT: (35.0, 0.0),
    HeadAction.TURN_RIGHT: (-35.0, 0.0),
    HeadAction.LOOK_UP: (0.0, 22.0),
}


def segments_for(actions: list[HeadAction], speak: bool = True) -> list[Segment]:
    """A natural attempt: rest, each movement with a return to centre, then speech."""
    segs = [Segment(1.0)]
    for action in actions:
        yaw, pitch = _POSES[action]
        segs += [Segment(0.3, yaw / 2, pitch / 2), Segment(0.8, yaw, pitch), Segment(0.6)]
    segs.append(Segment(2.5, speaking=speak))
    segs.append(Segment(0.6))
    return segs


def build(
    segments: list[Segment],
    seed: int = 3,
    mouth_moves: bool = True,
    audio_offset: float = 0.0,
    silent: bool = False,
    jaw_jitter: float = 0.0,
    voice_level: float = 0.4,
    noise_level: float = 0.002,
) -> Scenario:
    """Render segments into frame observations and audio.

    Speech is a 180 Hz tone whose loudness follows a 3.3 Hz syllable rhythm;
    the mouth opens with the same rhythm, so lip sync is genuinely correlated.

    Args:
        segments: What happens, in order.
        seed: Random seed for small measurement noise.
        mouth_moves: False simulates a photo or mask: voice heard, mouth still.
        audio_offset: Shift the voice later by this many seconds (dubbing).
        silent: Produce no audio at all.
        jaw_jitter: Random mouth-reading jitter on every frame, as a turning
            head causes on a photo.
        voice_level: Peak loudness of the voice.
        noise_level: Loudness of the background noise.

    Returns:
        The scenario.
    """
    rng = random.Random(seed)
    observations: list[FrameObservation] = []
    starts: list[float] = []
    t0 = 0.0
    speech_spans: list[tuple[float, float]] = []
    for seg in segments:
        starts.append(t0)
        if seg.speaking:
            speech_spans.append((t0, t0 + seg.seconds))
        n = round(seg.seconds * FPS)
        for k in range(n):
            t = round(t0 + k / FPS, 4)
            syllable = 0.5 + 0.5 * math.sin(2 * math.pi * 3.3 * (t - t0)) if seg.speaking else 0.0
            jaw = 0.05 + (0.45 * syllable if (seg.speaking and mouth_moves) else 0.0)
            observations.append(
                FrameObservation(
                    t=t,
                    face_count=seg.faces,
                    yaw=None if seg.faces == 0 else seg.yaw + rng.uniform(-1.5, 1.5),
                    pitch=None if seg.faces == 0 else seg.pitch + rng.uniform(-1.5, 1.5),
                    jaw_open=None
                    if seg.faces == 0
                    else jaw + rng.uniform(-0.005, 0.005) + rng.uniform(-jaw_jitter, jaw_jitter),
                    blink=0.1,
                )
            )
        t0 += seg.seconds
    # Re-time frames to an exact fps grid like the decoder produces.
    frame_times = [i / FPS for i in range(len(observations))]
    for obs, t in zip(observations, frame_times, strict=True):
        obs.t = t

    total = len(observations) / FPS
    samples: list[float] = []
    if not silent:
        for i in range(int(total * AUDIO_RATE)):
            t = i / AUDIO_RATE
            level = noise_level * rng.uniform(-1, 1)
            for start, end in speech_spans:
                ts = t - audio_offset
                if start <= ts < end:
                    syllable = 0.5 + 0.5 * math.sin(2 * math.pi * 3.3 * (ts - start))
                    level += voice_level * syllable * math.sin(2 * math.pi * 180 * t)
            samples.append(level)
    return Scenario(observations, frame_times, samples, AUDIO_RATE, starts)
