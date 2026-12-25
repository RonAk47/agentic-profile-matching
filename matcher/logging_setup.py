"""Structured logging.

`key=value` lines are easy to grep and parse. Call `configure_logging()` once at process
entry (scripts, Streamlit app); library modules just use `logging.getLogger(__name__)`.
Never log resume text or secrets: log `candidate_id`s and counts instead.
"""

from __future__ import annotations

import logging
import sys

_FORMAT = "ts=%(asctime)s level=%(levelname)s logger=%(name)s msg=%(message)s"
_NOISY = ("httpx", "httpcore", "openai", "groq", "chromadb", "urllib3")


def configure_logging(level: str | None = None) -> None:
    from matcher.config import get_settings

    resolved = (level or get_settings().log_level).upper()
    logging.basicConfig(level=resolved, format=_FORMAT, stream=sys.stderr, force=True)
    # Third-party HTTP clients log full request lines at INFO; keep them quiet.
    for name in _NOISY:
        logging.getLogger(name).setLevel(max(logging.WARNING, logging.getLevelName(resolved)))
