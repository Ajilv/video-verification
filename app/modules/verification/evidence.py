"""Optional evidence for human review.

When ``VERIFICATION_EVIDENCE_DIR`` is set, attempts whose decision is listed in
``VERIFICATION_EVIDENCE_DECISIONS`` (``review`` by default) are kept on disk,
one folder per attempt::

    <dir>/<UTC time>_<session_id>/
        video.<ext>          the uploaded recording
        reference.img        the reference photo, if one was sent
        result.json          the full result, plus the expected digits and the
                             transcript, which the API response never carries

Folders older than ``VERIFICATION_EVIDENCE_RETENTION_DAYS`` are deleted each
time something new is saved. This is biometric data: restrict who can read the
directory, and say in your privacy notice that review recordings are kept.
"""

import json
import os
import shutil
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.common.logger import get_logger

logger = get_logger(__name__)


class EvidenceStore:
    """Writes and expires review evidence."""

    def __init__(
        self,
        directory: str,
        decisions: list[str],
        retention_days: int,
        clock: Callable[[], float] = time.time,
    ):
        self.directory = Path(directory)
        self.decisions = set(decisions)
        self.retention_seconds = retention_days * 86400
        self._clock = clock

    def wanted(self, decision: str) -> bool:
        """Say whether attempts with this decision are kept.

        Args:
            decision: ``approved``, ``review`` or ``rejected``.

        Returns:
            True if the decision is on the configured list.
        """
        return decision in self.decisions

    def save(
        self,
        session_id: str,
        video: bytes,
        ext: str,
        reference: bytes | None,
        result: dict[str, Any],
    ) -> Path:
        """Write one attempt's evidence, then purge expired folders.

        Args:
            session_id: The session answered (URL-safe characters only).
            video: The uploaded recording.
            ext: Its container format, such as ``webm``.
            reference: The reference photo, if any.
            result: The result to store as ``result.json``.

        Returns:
            The folder written.
        """
        stamp = datetime.fromtimestamp(self._clock(), tz=UTC).strftime("%Y%m%dT%H%M%SZ")
        folder = self.directory / f"{stamp}_{session_id}"
        folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        (folder / f"video.{ext}").write_bytes(video)
        if reference:
            (folder / "reference.img").write_bytes(reference)
        (folder / "result.json").write_text(
            json.dumps(result, indent=2, default=str), encoding="utf-8"
        )
        self.purge()
        return folder

    def purge(self) -> int:
        """Delete evidence folders older than the retention period.

        Returns:
            How many folders were deleted.
        """
        if not self.directory.is_dir():
            return 0
        cutoff = self._clock() - self.retention_seconds
        removed = 0
        for entry in self.directory.iterdir():
            if entry.is_dir() and os.path.getmtime(entry) < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        if removed:
            logger.info("Expired review evidence deleted", extra={"folders": removed})
        return removed
