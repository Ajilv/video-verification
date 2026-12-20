"""Session, replay and attempt storage for video verification.

``InMemorySessionStore`` is per-process: correct for a single worker. With
several workers or replicas a session created on one would be unknown to
another, so use ``RedisSessionStore`` (``VERIFICATION_REDIS_URL``) there. Both
implement the same ``SessionStore`` interface.
"""

import json
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

from app.common.exceptions import VerificationBusyError, VerificationSubjectMismatchError
from app.modules.verification.models import Challenge, HeadAction, VerificationSession


class SessionStore(Protocol):
    """Where sessions and seen-video fingerprints live."""

    def create(
        self, subject_id: str, language: str, challenge: Challenge, ttl_seconds: int
    ) -> VerificationSession:
        """Store a new session and return it."""
        ...

    def consume(self, session_id: str, subject_id: str) -> VerificationSession | None:
        """Remove and return a live session, or None if unknown or expired."""
        ...

    def mark_video_seen(self, fingerprint: str, ttl_seconds: int) -> bool:
        """Record a video fingerprint. Returns False if it was already recorded."""
        ...

    def forget_video(self, fingerprint: str) -> None:
        """Drop a fingerprint, for an attempt that could not be analysed."""
        ...

    def record_attempt(self, subject_id: str, limit: int, window_seconds: int) -> int:
        """Count an attempt. Returns 0 if allowed, else seconds until the next one is."""
        ...


class InMemorySessionStore:
    """Thread-safe, TTL-bounded, single-use session store."""

    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        max_sessions: int = 10_000,
        max_fingerprints: int = 100_000,
    ):
        self._clock = clock
        self._max_sessions = max_sessions
        self._max_fingerprints = max_fingerprints
        self._sessions: dict[str, VerificationSession] = {}
        self._seen_videos: dict[str, float] = {}
        self._attempts: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _purge(self, now: float) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.expires_at <= now]
        for sid in expired:
            del self._sessions[sid]
        stale = [fp for fp, until in self._seen_videos.items() if until <= now]
        for fp in stale:
            del self._seen_videos[fp]

    def create(
        self, subject_id: str, language: str, challenge: Challenge, ttl_seconds: int
    ) -> VerificationSession:
        """Store a new session, replacing any open session for the same subject.

        One open session per subject means a caller cannot fill the store with
        sessions for one person, and an abandoned attempt never blocks a new one.

        Args:
            subject_id: Who the session is for.
            language: Language the digits will be spoken in.
            challenge: The random challenge.
            ttl_seconds: How long the session stays usable.

        Returns:
            The stored session.

        Raises:
            VerificationBusyError: If the store is full of live sessions.
        """
        now = self._clock()
        session = VerificationSession(
            session_id=secrets.token_urlsafe(24),
            subject_id=subject_id,
            language=language,
            challenge=challenge,
            created_at=now,
            expires_at=now + ttl_seconds,
        )
        with self._lock:
            self._purge(now)
            for sid in [k for k, v in self._sessions.items() if v.subject_id == subject_id]:
                del self._sessions[sid]
            if len(self._sessions) >= self._max_sessions:
                raise VerificationBusyError()
            self._sessions[session.session_id] = session
        return session

    def consume(self, session_id: str, subject_id: str) -> VerificationSession | None:
        """Take a session out of the store so it can never be used twice.

        The subject is checked before the session is taken, in the same locked
        step, so a submission naming the wrong subject cannot burn the real
        subject's session.

        Args:
            session_id: The session to take.
            subject_id: Who the submission is for.

        Returns:
            The session, or None if it is unknown, expired or already used.

        Raises:
            VerificationSubjectMismatchError: If the session belongs to someone else.
        """
        now = self._clock()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.expires_at <= now:
                self._sessions.pop(session_id, None)
                return None
            if session.subject_id != subject_id:
                raise VerificationSubjectMismatchError()
            del self._sessions[session_id]
        return session

    def mark_video_seen(self, fingerprint: str, ttl_seconds: int) -> bool:
        """Remember a video's hash so the same file cannot be submitted again.

        Args:
            fingerprint: SHA-256 of the uploaded bytes.
            ttl_seconds: How long to remember it.

        Returns:
            True the first time a fingerprint is seen, False on a repeat.
        """
        now = self._clock()
        with self._lock:
            self._purge(now)
            if fingerprint in self._seen_videos:
                return False
            self._seen_videos[fingerprint] = now + ttl_seconds
            while len(self._seen_videos) > self._max_fingerprints:
                # Oldest first: dicts keep insertion order.
                del self._seen_videos[next(iter(self._seen_videos))]
            return True

    def forget_video(self, fingerprint: str) -> None:
        """Drop a fingerprint, so a video that could not be analysed can be sent again.

        Args:
            fingerprint: SHA-256 of the uploaded bytes.
        """
        with self._lock:
            self._seen_videos.pop(fingerprint, None)

    def record_attempt(self, subject_id: str, limit: int, window_seconds: int) -> int:
        """Count one attempt for a subject, refusing it past the limit.

        A sliding window: at most ``limit`` attempts in any ``window_seconds``.
        A refused attempt is not counted, so waiting always works.

        Args:
            subject_id: Who the attempt is for.
            limit: Attempts allowed in the window.
            window_seconds: Length of the window.

        Returns:
            0 when the attempt is allowed, otherwise the whole seconds until
            the oldest attempt leaves the window.
        """
        now = self._clock()
        with self._lock:
            stamps = self._attempts.setdefault(subject_id, deque())
            while stamps and stamps[0] <= now - window_seconds:
                stamps.popleft()
            if len(stamps) >= limit:
                return max(1, int(stamps[0] + window_seconds - now + 0.999))
            stamps.append(now)
            if len(self._attempts) > self._max_sessions:
                # Drop subjects with no attempt left in their window.
                for key in [
                    k for k, v in self._attempts.items() if not v or v[-1] <= now - window_seconds
                ]:
                    del self._attempts[key]
            return 0


def _session_to_json(session: VerificationSession) -> str:
    return json.dumps(
        {
            "session_id": session.session_id,
            "subject_id": session.subject_id,
            "language": session.language,
            "actions": [a.value for a in session.challenge.actions],
            "digits": session.challenge.digits,
            "created_at": session.created_at,
            "expires_at": session.expires_at,
        }
    )


def _session_from_json(raw: str | bytes) -> VerificationSession:
    data = json.loads(raw)
    return VerificationSession(
        session_id=data["session_id"],
        subject_id=data["subject_id"],
        language=data["language"],
        challenge=Challenge(
            actions=[HeadAction(a) for a in data["actions"]], digits=data["digits"]
        ),
        created_at=data["created_at"],
        expires_at=data["expires_at"],
    )


class RedisSessionStore:
    """The same store on Redis, so several workers share sessions.

    Every key expires by itself. Single use comes from ``GETDEL``: of two
    workers consuming the same session at once, only one gets it. The subject
    is compared before that, so a wrong subject never deletes the session.
    Needs Redis 6.2 or later.
    """

    def __init__(self, client: Any, prefix: str = "vv", clock: Callable[[], float] = time.time):
        self._r = client
        self._prefix = prefix
        self._clock = clock

    def _key(self, *parts: str) -> str:
        return ":".join((self._prefix, *parts))

    def create(
        self, subject_id: str, language: str, challenge: Challenge, ttl_seconds: int
    ) -> VerificationSession:
        """Store a new session, replacing any open session for the same subject.

        Args:
            subject_id: Who the session is for.
            language: Language the digits will be spoken in.
            challenge: The random challenge.
            ttl_seconds: How long the session stays usable.

        Returns:
            The stored session.
        """
        now = self._clock()
        session = VerificationSession(
            session_id=secrets.token_urlsafe(24),
            subject_id=subject_id,
            language=language,
            challenge=challenge,
            created_at=now,
            expires_at=now + ttl_seconds,
        )
        subject_key = self._key("subject", subject_id)
        self._r.set(
            self._key("session", session.session_id), _session_to_json(session), ex=ttl_seconds
        )
        # One open session per subject: point the subject at the new session
        # and delete the one it pointed at before.
        previous = self._r.set(subject_key, session.session_id, ex=ttl_seconds, get=True)
        if previous:
            old = previous.decode() if isinstance(previous, bytes) else previous
            self._r.delete(self._key("session", old))
        return session

    def consume(self, session_id: str, subject_id: str) -> VerificationSession | None:
        """Take a session out of the store so it can never be used twice.

        Args:
            session_id: The session to take.
            subject_id: Who the submission is for.

        Returns:
            The session, or None if it is unknown, expired or already used.

        Raises:
            VerificationSubjectMismatchError: If the session belongs to someone else.
        """
        key = self._key("session", session_id)
        raw = self._r.get(key)
        if raw is None:
            return None
        if _session_from_json(raw).subject_id != subject_id:
            raise VerificationSubjectMismatchError()
        taken = self._r.getdel(key)
        if taken is None:
            return None  # another worker took it first
        session = _session_from_json(taken)
        if session.expires_at <= self._clock():
            return None
        return session

    def mark_video_seen(self, fingerprint: str, ttl_seconds: int) -> bool:
        """Remember a video's hash so the same file cannot be submitted again.

        Args:
            fingerprint: SHA-256 of the uploaded bytes.
            ttl_seconds: How long to remember it.

        Returns:
            True the first time a fingerprint is seen, False on a repeat.
        """
        return bool(self._r.set(self._key("video", fingerprint), 1, nx=True, ex=ttl_seconds))

    def forget_video(self, fingerprint: str) -> None:
        """Drop a fingerprint, so a video that could not be analysed can be sent again.

        Args:
            fingerprint: SHA-256 of the uploaded bytes.
        """
        self._r.delete(self._key("video", fingerprint))

    def record_attempt(self, subject_id: str, limit: int, window_seconds: int) -> int:
        """Count one attempt for a subject, refusing it past the limit.

        A fixed window that starts at the subject's first attempt. A refused
        attempt is not counted.

        Args:
            subject_id: Who the attempt is for.
            limit: Attempts allowed in the window.
            window_seconds: Length of the window.

        Returns:
            0 when the attempt is allowed, otherwise the seconds until the
            window resets.
        """
        key = self._key("attempts", subject_id)
        count = self._r.incr(key)
        if count == 1:
            self._r.expire(key, window_seconds)
        if count > limit:
            self._r.decr(key)
            ttl = self._r.ttl(key)
            return int(ttl) if ttl and ttl > 0 else window_seconds
        return 0
