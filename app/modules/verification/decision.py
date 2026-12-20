"""Turn individual check results into one decision.

Rules, in order:
1. Any check marked FAILED rejects the attempt.
2. Otherwise any WARNING sends it to human review.
3. Otherwise it is approved.

Soft evidence (prompt timing, a borderline face match, weak or shifted lip
sync, a mouth that moves while silent) reports WARNING, so a person looks
before an adverse outcome rests on it. Two lip-sync results do reject: a
mouth that does not move while a voice is heard, and one that moves no more
while speaking than while silent and does not follow the voice. Both are
measured, not judged, and the user may record again.
"""

from app.modules.verification.models import CheckResult, CheckStatus, Decision

# Reasons after which recording again is pointless: the person in the video
# is not the person on file, or the face changed partway through. Someone else
# in the frame is not here: moving away from a poster or a passer-by fixes it.
_NO_RETRY_REASONS = {"face_mismatch", "identity_changed"}


def decide(checks: dict[str, CheckResult]) -> tuple[Decision, list[str], bool]:
    """Combine check results.

    Args:
        checks: Results keyed by check name.

    Returns:
        ``(decision, reasons, retry_allowed)``. ``reasons`` lists the reason
        codes of failed checks for a reject, or of warnings for a review.
    """
    failed = [c.reason or name for name, c in checks.items() if c.status == CheckStatus.FAILED]
    if failed:
        retry = not any(r in _NO_RETRY_REASONS for r in failed)
        return Decision.REJECTED, failed, retry
    warnings = [c.reason or name for name, c in checks.items() if c.status == CheckStatus.WARNING]
    if warnings:
        return Decision.REVIEW, warnings, True
    return Decision.APPROVED, [], False
