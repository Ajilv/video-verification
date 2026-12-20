"""Filtering for Whisper's silence hallucination.

Both STT providers here run on Whisper (OpenAI's hosted ``whisper-1`` and,
locally, Faster-Whisper) — a model trained on a huge corpus of YouTube
captions. Handed audio with no real speech in it (silence, a mic that started
a beat late, background noise only), Whisper does not report "nothing said";
it produces a plausible-sounding caption instead. That is not a transcription
of what was said — it is a training artifact.

``no_speech_prob`` — Whisper's own per-segment estimate that a segment is not
speech at all — is the signal that catches it, calibrated against the real
API rather than assumed: three separate silent clips against the live
``whisper-1`` endpoint all transcribed as ``"you"`` with
``no_speech_prob=0.943``; four short genuine words ("Yes", "Kochi", "two",
"okay"), round-tripped through real TTS and back through the same endpoint,
topped out at ``0.364``. ``avg_logprob`` turned out not to separate the two
cases at all in that same data (-0.48 to -0.83 for genuine speech, -0.52 for
the hallucination) — confident-sounding wording is not, on its own, evidence
of real speech, so this does not also gate on it.

Segment shape is not uniform across callers: the live OpenAI SDK returns each
segment as a plain ``dict``, while Faster-Whisper's own segments are objects
with attributes. Both are read via :func:`_field` rather than assuming either
shape — a mismatch here would make the filter silently inert (or crash) on
whichever shape wasn't anticipated.
"""

from typing import Any

#: Above this, Whisper itself is saying "this segment is probably not
#: speech" — see the module docstring for the live numbers behind this value.
NO_SPEECH_PROB_THRESHOLD = 0.6


def _field(segment: Any, name: str) -> Any:
    """Read one field off a segment, whether it's a dict or an attribute-object.

    Args:
        segment: A transcription segment in either shape.
        name: The field to read.

    Returns:
        The field's value, or None if absent in either shape.
    """
    if isinstance(segment, dict):
        return segment.get(name)
    return getattr(segment, name, None)


def is_hallucinated_segment(segment: Any) -> bool:
    """Say whether Whisper's own confidence signal marks this segment as noise.

    Args:
        segment: A transcription segment carrying Whisper's confidence fields.

    Returns:
        True when ``no_speech_prob`` is present and above the threshold.
        False when it's missing, since a provider or response shape that
        doesn't carry it must not be treated as evidence of silence.
    """
    no_speech_prob = _field(segment, "no_speech_prob")
    if not isinstance(no_speech_prob, int | float):
        return False
    return no_speech_prob > NO_SPEECH_PROB_THRESHOLD


def join_real_speech(segments: list[Any]) -> str:
    """Join segment texts, dropping any Whisper itself flags as hallucinated.

    Args:
        segments: The segments returned for one transcription.

    Returns:
        The kept segments' text, joined and trimmed. Empty when every
        segment was flagged — silence is a valid result, not an error.
    """
    kept = [
        str(_field(segment, "text") or "").strip()
        for segment in segments
        if not is_hallucinated_segment(segment)
    ]
    return " ".join(part for part in kept if part).strip()
