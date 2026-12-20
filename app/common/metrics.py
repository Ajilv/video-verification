"""Prometheus metrics: counts and timings only, never personal data.

Exposed at ``/metrics`` when ``METRICS_ENABLED`` is true. If
``prometheus-client`` is not installed every function here does nothing.
"""

from typing import Any

try:
    from prometheus_client import (
        CONTENT_TYPE_LATEST,
        CollectorRegistry,
        Counter,
        Histogram,
        generate_latest,
    )

    AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the install
    AVAILABLE = False

REGISTRY: Any = None
_sessions: Any = None
_decisions: Any = None
_reasons: Any = None
_errors: Any = None
_duration: Any = None

if AVAILABLE:
    REGISTRY = CollectorRegistry()
    _sessions = Counter(
        "verification_sessions_created",
        "Verification sessions issued",
        registry=REGISTRY,
    )
    _decisions = Counter(
        "verification_decisions",
        "Verification results by decision",
        ["decision"],
        registry=REGISTRY,
    )
    _reasons = Counter(
        "verification_reasons",
        "Reason codes in verification results",
        ["reason"],
        registry=REGISTRY,
    )
    _errors = Counter(
        "verification_errors",
        "Verification requests refused, by HTTP status",
        ["status"],
        registry=REGISTRY,
    )
    _duration = Histogram(
        "verification_processing_seconds",
        "Time to analyse one video",
        buckets=(1, 2, 3, 5, 8, 13, 20, 30, 60, 90),
        registry=REGISTRY,
    )


def session_created() -> None:
    """Count an issued session."""
    if AVAILABLE:
        _sessions.inc()


def verification_finished(decision: str, reasons: list[str], seconds: float) -> None:
    """Count a finished verification.

    Args:
        decision: ``approved``, ``review`` or ``rejected``.
        reasons: Reason codes in the result.
        seconds: Processing time.
    """
    if not AVAILABLE:
        return
    _decisions.labels(decision=decision).inc()
    for reason in reasons:
        _reasons.labels(reason=reason).inc()
    _duration.observe(seconds)


def request_refused(status_code: int) -> None:
    """Count a verification request answered with an error status.

    Args:
        status_code: The HTTP status sent back.
    """
    if AVAILABLE:
        _errors.labels(status=str(status_code)).inc()


def render() -> tuple[bytes, str]:
    """Return the metrics in Prometheus text format.

    Returns:
        ``(body, content_type)``.
    """
    if not AVAILABLE:
        return b"", "text/plain"
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
