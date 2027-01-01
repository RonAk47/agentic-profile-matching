"""Latency, failures and fallbacks for each LLM provider attempt."""

from __future__ import annotations

import logging
import statistics
import threading
import time
from collections import Counter, defaultdict, deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.rate_limiters import InMemoryRateLimiter

log = logging.getLogger(__name__)

WINDOW = 500  # latencies kept per provider

# None means the limiter was never asked, so the reply came from the cache.
_limiter_wait: ContextVar[float | None] = ContextVar("limiter_wait", default=None)


class TimedRateLimiter(InMemoryRateLimiter):
    def acquire(self, *, blocking: bool = True) -> bool:
        start = time.perf_counter()
        try:
            return super().acquire(blocking=blocking)
        finally:
            _limiter_wait.set(time.perf_counter() - start)


def failure_kind(exc: BaseException) -> str:
    """Fixed label for a provider error; the message itself may quote the prompt."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("status_code", "code"):
            status = getattr(current, attr, None)
            if isinstance(status, int):
                if status == 429:
                    return "rate_limit"
                if status in (401, 403):
                    return "auth"
                if status == 408:
                    return "timeout"
                if 400 <= status < 500:
                    return "bad_request"
                if status >= 500:
                    return "server"
        name = type(current).__name__.lower()
        if "timeout" in name:
            return "timeout"
        if "connect" in name:
            return "connection"
        if "validation" in name or "parser" in name:
            return "bad_output"
        current = current.__cause__ or current.__context__
    return "other"


@dataclass
class _Provider:
    calls: int = 0
    cached: int = 0
    fallbacks: int = 0
    failures: Counter = field(default_factory=Counter)
    latencies: deque = field(default_factory=lambda: deque(maxlen=WINDOW))


class ProviderStats:
    """In-process totals. The log lines are the durable record."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._providers: dict[str, _Provider] = defaultdict(_Provider)

    def record(self, provider: str, *, seconds: float, failure: str | None, cached: bool) -> None:
        with self._lock:
            p = self._providers[provider]
            if cached:
                p.cached += 1
            else:
                p.calls += 1
                p.latencies.append(seconds)
            if failure:
                p.failures[failure] += 1

    def record_fallback(self, provider: str) -> None:
        with self._lock:
            self._providers[provider].fallbacks += 1

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "provider": name,
                    "calls": p.calls,
                    "cached": p.cached,
                    "failures": p.failures.total(),
                    "failure_kinds": dict(p.failures),
                    "fallbacks": p.fallbacks,
                    "p50_ms": _percentile(p.latencies, 50),
                    "p95_ms": _percentile(p.latencies, 95),
                }
                for name, p in self._providers.items()
            ]

    def reset(self) -> None:
        with self._lock:
            self._providers.clear()


def _percentile(seconds: deque, pct: int) -> float | None:
    if not seconds:
        return None
    if len(seconds) == 1:
        return round(seconds[0] * 1000, 1)
    cuts = statistics.quantiles(seconds, n=100, method="inclusive")
    return round(cuts[pct - 1] * 1000, 1)


STATS = ProviderStats()


@dataclass
class _Attempt:
    root: UUID
    started: float
    call_started: float | None = None
    call_seconds: float | None = None
    wait: float | None = None


class ProviderMonitor(BaseCallbackHandler):
    """Watches one provider's position in a fallback chain.

    The outermost run is the attempt, so output that fails to parse counts as a failure
    even though the provider call itself succeeded.
    """

    def __init__(self, provider: str, model: str, position: int, next_provider: str | None) -> None:
        self.provider = provider
        self.model = model
        self.position = position
        self.next_provider = next_provider
        self._lock = threading.Lock()
        self._runs: dict[UUID, _Attempt] = {}

    def _start(self, run_id: UUID, parent: UUID | None) -> _Attempt:
        with self._lock:
            attempt = self._runs.get(parent) if parent else None
            attempt = attempt or _Attempt(root=run_id, started=time.perf_counter())
            self._runs[run_id] = attempt
            return attempt

    def _finish(self, run_id: UUID, error: BaseException | None) -> None:
        with self._lock:
            attempt = self._runs.pop(run_id, None)
        if attempt is not None and attempt.root == run_id:
            self._report(attempt, error)

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kwargs) -> None:
        self._start(run_id, parent_run_id)

    def on_chain_end(self, outputs, *, run_id, **kwargs) -> None:
        self._finish(run_id, None)

    def on_chain_error(self, error, *, run_id, **kwargs) -> None:
        self._finish(run_id, error)

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, **kwargs
    ) -> None:
        attempt = self._start(run_id, parent_run_id)
        attempt.call_started = time.perf_counter()
        _limiter_wait.set(None)

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        self._end_call(run_id)
        self._finish(run_id, None)

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        self._end_call(run_id)
        self._finish(run_id, error)

    def _end_call(self, run_id: UUID) -> None:
        attempt = self._runs.get(run_id)
        if attempt and attempt.call_started is not None:
            attempt.call_seconds = time.perf_counter() - attempt.call_started
            attempt.wait = _limiter_wait.get()

    def _report(self, attempt: _Attempt, error: BaseException | None) -> None:
        elapsed = attempt.call_seconds or 0.0
        cached = error is None and attempt.wait is None
        seconds = max(0.0, elapsed - (attempt.wait or 0.0))
        failure = failure_kind(error) if error is not None else None
        outcome = "error" if failure else ("cached" if cached else "ok")
        STATS.record(self.provider, seconds=seconds, failure=failure, cached=cached)
        log.log(
            logging.WARNING if failure else logging.INFO,
            "event=llm_call outcome=%s provider=%s model=%s position=%d failure=%s error=%s "
            "duration_ms=%.1f limiter_wait_ms=%.1f",
            outcome,
            self.provider,
            self.model,
            self.position,
            failure or "-",
            type(error).__name__ if error is not None else "-",
            seconds * 1000,
            (attempt.wait or 0.0) * 1000,
        )
        # Only an Exception moves on to the next provider; an interrupt stops the chain.
        if not isinstance(error, Exception):
            return
        if self.next_provider:
            STATS.record_fallback(self.provider)
            log.warning(
                "event=llm_fallback from=%s to=%s reason=%s",
                self.provider,
                self.next_provider,
                failure,
            )
        else:
            log.error("event=llm_exhausted last_provider=%s reason=%s", self.provider, failure)
