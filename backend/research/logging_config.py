"""Console logging for the research backend.

The backend logs every LLM request/response pair so that a repair can be
audited from the terminal: the prompt contains the retrieved DKB rules and CL
cases, and the response is the raw model output.  Prompt bodies can be hidden
with ``RESEARCH_LOG_LLM_IO=0`` when the data is sensitive.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Optional

_LOGGER_NAME = "research"
_HANDLER_MARKER = "_astra_research_handler"


def configure_research_logging(level: Optional[str] = None) -> None:
    """Attach one console handler to the ``research`` logger tree.

    Idempotent: calling it again (for example under uvicorn's reloader) does not
    duplicate log lines.  ``RESEARCH_LOG_LEVEL`` defaults to ``INFO``.
    """

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(_resolve_level(level or os.getenv("RESEARCH_LOG_LEVEL", "INFO")))

    if any(getattr(handler, _HANDLER_MARKER, False) for handler in logger.handlers):
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    setattr(handler, _HANDLER_MARKER, True)
    logger.addHandler(handler)
    # Keep third-party loggers quiet; only the research package is configured.
    logger.propagate = False


def _resolve_level(value: str) -> int:
    level = getattr(logging, value.strip().upper(), None)
    return level if isinstance(level, int) else logging.INFO


def llm_io_logging_enabled() -> bool:
    """Whether to include full prompt/response bodies in LLM logs."""

    value = os.getenv("RESEARCH_LOG_LLM_IO", "1").strip().lower()
    return value not in {"0", "false", "no", "off"}


__all__ = ["configure_research_logging", "llm_io_logging_enabled"]
