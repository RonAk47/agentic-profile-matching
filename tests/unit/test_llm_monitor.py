"""Provider latency, failure and fallback reporting."""

import logging
import time

import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from matcher import llm
from matcher.config import Settings
from matcher.llm_monitor import STATS, ProviderMonitor, TimedRateLimiter, failure_kind

PRIVATE = "jane@example.com"


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"request was: {PRIVATE}")
        self.status_code = status_code


class Model(GenericFakeChatModel):
    name_: str = "gemini"
    fails: object = None
    delay: float = 0

    @property
    def _llm_type(self):
        return self.name_

    def _generate(self, *args, **kwargs):
        time.sleep(self.delay)
        if self.fails:
            raise self.fails
        return super()._generate(*args, **kwargs)


def model(name, text="hi", **kwargs):
    limiter = TimedRateLimiter(requests_per_second=100, check_every_n_seconds=0.01)
    return Model(name_=name, messages=iter([AIMessage(text)] * 5), rate_limiter=limiter, **kwargs)


@pytest.fixture(autouse=True)
def clean_stats():
    STATS.reset()
    yield
    STATS.reset()


@pytest.fixture
def chain(monkeypatch):
    def build(*models, configure=lambda m: m):
        monkeypatch.setattr(llm, "_build_providers", lambda settings: list(models))
        return llm._with_fallbacks(configure, Settings(_env_file=None))

    return build


def stats():
    return {row["provider"]: row for row in STATS.snapshot()}


def test_failure_and_fallback_are_reported(chain, caplog):
    caplog.set_level(logging.INFO, logger="matcher.llm_monitor")
    run = chain(model("gemini", fails=StatusError(429)), model("groq"))

    assert run.invoke("hello").text == "hi"

    lines = [r.getMessage() for r in caplog.records]
    assert "outcome=error provider=gemini" in lines[0]
    assert "failure=rate_limit error=StatusError" in lines[0]
    assert lines[1] == "event=llm_fallback from=gemini to=groq reason=rate_limit"
    assert "outcome=ok provider=groq" in lines[2]
    assert PRIVATE not in caplog.text
    assert stats()["gemini"]["fallbacks"] == 1
    assert stats()["groq"]["failures"] == 0


def test_last_provider_failing_is_reported_as_exhausted(chain, caplog):
    run = chain(model("gemini", fails=StatusError(500)), model("groq", fails=StatusError(401)))
    with pytest.raises(StatusError):
        run.invoke("hello")
    assert "event=llm_exhausted last_provider=groq reason=auth" in caplog.text
    assert stats()["groq"]["fallbacks"] == 0


def test_unparseable_output_counts_as_a_provider_failure(chain, caplog):
    class Answer(BaseModel):
        score: int

    def configure(m):
        return m | RunnableLambda(lambda msg: Answer.model_validate_json(msg.text))

    run = chain(model("gemini", "not json"), model("groq", '{"score": 3}'), configure=configure)
    assert run.invoke("hello").score == 3
    assert stats()["gemini"]["failure_kinds"] == {"bad_output": 1}
    assert stats()["gemini"]["calls"] == stats()["groq"]["calls"] == 1


def test_limiter_wait_is_not_counted_as_latency(chain, caplog):
    caplog.set_level(logging.INFO, logger="matcher.llm_monitor")
    slow = model("gemini", delay=0.02)
    slow.rate_limiter = TimedRateLimiter(requests_per_second=5, check_every_n_seconds=0.01)
    chain(slow).invoke("hello")
    wait = float(caplog.records[0].getMessage().rsplit("limiter_wait_ms=", 1)[1])
    assert wait > 100
    assert 15 < stats()["gemini"]["p50_ms"] < 100


def test_cache_hits_are_separate_from_calls(chain):
    run = chain(model("gemini", cache=InMemoryCache()))
    run.invoke("hello")
    run.invoke("hello")
    assert (stats()["gemini"]["calls"], stats()["gemini"]["cached"]) == (1, 1)


def test_parallel_calls_are_all_counted(chain):
    run = chain(model("gemini"))
    run.batch(["a", "b", "c", "d"])
    assert stats()["gemini"]["calls"] == 4


def test_finished_attempts_are_forgotten(chain):
    monitor = ProviderMonitor("gemini", "m", 1, None)
    model("gemini").with_config(callbacks=[monitor]).invoke("hello")
    assert monitor._runs == {}


class Strict(BaseModel):
    score: int


def test_failure_kind_looks_through_wrappers():
    try:
        try:
            raise StatusError(503)
        except StatusError as exc:
            raise RuntimeError("wrapped") from exc
    except RuntimeError as exc:
        assert failure_kind(exc) == "server"
    assert failure_kind(TimeoutError()) == "timeout"
    assert failure_kind(ConnectionError()) == "connection"
    assert failure_kind(ValueError()) == "other"
    with pytest.raises(ValidationError) as bad:
        Strict.model_validate({})
    assert failure_kind(bad.value) == "bad_output"


def test_real_providers_are_named():
    s = Settings(_env_file=None, google_api_key="g", groq_api_key="x", openrouter_api_key="y")
    assert [llm.PROVIDER_NAMES[m._llm_type] for m in llm.provider_models(s)] == [
        "gemini",
        "groq",
        "openrouter",
    ]
