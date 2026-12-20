"""JSON logging on stdout."""

import logging
import sys
from datetime import UTC, datetime

from pythonjsonlogger import jsonlogger

SERVICE_NAME = "video-verification"


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """JSON log formatter that stamps every record with service metadata."""

    def add_fields(self, log_record, record, message_dict):
        """Add timestamp, level and service name to the emitted record.

        Args:
            log_record: The dict being assembled for output.
            record: The original :class:`logging.LogRecord`.
            message_dict: Extra fields parsed from the log message.
        """
        super().add_fields(log_record, record, message_dict)
        log_record["timestamp"] = datetime.now(UTC).isoformat()
        log_record["level"] = record.levelname.lower()
        log_record["service"] = SERVICE_NAME
        if not log_record.get("message"):
            log_record["message"] = record.getMessage()


def setup_logging(log_level: str = "info") -> None:
    """Configure root logging to emit JSON on stdout.

    Args:
        log_level: Level name such as "info" or "debug". Unknown names fall back
            to INFO.
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(CustomJsonFormatter(fmt="%(timestamp)s %(level)s %(service)s %(message)s"))
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.error").setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger.

    Args:
        name: Usually ``__name__`` of the calling module.

    Returns:
        The logger.
    """
    return logging.getLogger(name)
