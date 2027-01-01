"""Latency and outcome of an operation, as one structured log line.

Fields must be ids, counts or fixed names. Never pass resume text, queries or exception messages.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass
class Observation:
    """Set `outcome` to record a failure that was returned rather than raised."""

    outcome: str = "ok"


@contextmanager
def observe(event: str, **fields: str | int | float) -> Iterator[Observation]:
    """Time the block. Exceptions are logged by type only and always re-raised."""
    observation = Observation()
    error = "-"
    start = time.perf_counter()
    try:
        yield observation
    except BaseException as exc:  # includes cancellation, which is an outcome worth seeing
        observation.outcome = "error" if isinstance(exc, Exception) else "cancelled"
        error = type(exc).__name__
        raise
    finally:
        extra = "".join(f" {key}={value}" for key, value in fields.items())
        log.log(
            logging.INFO if observation.outcome == "ok" else logging.WARNING,
            "event=%s outcome=%s error=%s duration_ms=%.1f%s",
            event,
            observation.outcome,
            error,
            (time.perf_counter() - start) * 1000,
            extra,
        )
