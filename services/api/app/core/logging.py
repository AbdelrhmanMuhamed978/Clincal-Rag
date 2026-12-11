"""Structured logging setup."""
from __future__ import annotations

import logging
import sys

import structlog

from app.core.config import get_settings
from app.rag.phi import redact_identifiers


def scrub_phi(_logger, _method, event_dict):
    """Strip direct identifiers from every string field before rendering."""
    for key, value in event_dict.items():
        if isinstance(value, str):
            event_dict[key], _ = redact_identifiers(value)
    return event_dict


def configure_logging() -> None:
    settings = get_settings()
    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logging.basicConfig(stream=sys.stdout, level=level, format="%(message)s")

    processors: list = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        scrub_phi,
    ]
    if settings.is_dev:
        processors.append(structlog.dev.ConsoleRenderer())
    else:
        processors.append(structlog.processors.JSONRenderer())

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str = "clinical_rag"):
    return structlog.get_logger(name)
