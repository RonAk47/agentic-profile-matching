"""LLM factory: Groq primary, OpenRouter fallback (PLAN D6, D6a).

Why helpers instead of returning one chat model: `.with_fallbacks()` returns a Runnable
that no longer exposes `bind_tools` / `with_structured_output`. So we configure each
provider first, then wrap with fallbacks. Callers use:

    structured_llm(MySchema).invoke(messages)   # -> MySchema instance
    tool_llm(tools).invoke(messages)            # -> AIMessage with tool_calls
    chat_llm().invoke(messages)                 # -> AIMessage

Each provider client retries transient errors (incl. HTTP 429) with exponential backoff;
if the primary still fails, the call falls through to the next provider.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from matcher.config import Settings, get_settings

logger = logging.getLogger(__name__)


class LLMConfigError(RuntimeError):
    """Raised when no LLM provider is configured."""


@lru_cache(maxsize=1)
def _rate_limiter(requests_per_second: float) -> InMemoryRateLimiter:
    # One limiter per process: it throttles our own request rate across all nodes,
    # including parallel Round 2 branches.
    return InMemoryRateLimiter(
        requests_per_second=requests_per_second, check_every_n_seconds=0.1, max_bucket_size=3
    )


def _build_providers(settings: Settings) -> list[BaseChatModel]:
    """Return configured chat models in priority order (Groq first)."""
    limiter = _rate_limiter(settings.llm_requests_per_second)
    providers: list[BaseChatModel] = []

    if settings.groq_api_key:
        from langchain_groq import ChatGroq

        providers.append(
            ChatGroq(
                model=settings.groq_model,
                api_key=settings.groq_api_key,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                rate_limiter=limiter,
            )
        )

    if settings.openrouter_api_key:
        from langchain_openai import ChatOpenAI

        providers.append(
            ChatOpenAI(
                model=settings.openrouter_model,
                api_key=settings.openrouter_api_key,
                base_url=settings.openrouter_base_url,
                temperature=settings.llm_temperature,
                timeout=settings.llm_timeout_seconds,
                max_retries=settings.llm_max_retries,
                rate_limiter=limiter,
                default_headers={"X-Title": "agentic-profile-matching"},
            )
        )

    if not providers:
        raise LLMConfigError(
            "No LLM provider configured: set GROQ_API_KEY and/or OPENROUTER_API_KEY"
        )
    return providers


def _with_fallbacks(
    configure: Callable[[BaseChatModel], Runnable], settings: Settings | None = None
) -> Runnable:
    settings = settings or get_settings()
    primary, *fallbacks = [configure(m) for m in _build_providers(settings)]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def chat_llm(settings: Settings | None = None) -> Runnable:
    """Plain chat completion with provider fallback."""
    return _with_fallbacks(lambda m: m, settings)


def structured_llm(schema: type[BaseModel], settings: Settings | None = None) -> Runnable:
    """Chat model whose output is parsed and validated into `schema` (D5)."""
    return _with_fallbacks(lambda m: m.with_structured_output(schema), settings)


def tool_llm(tools: Sequence[Any], settings: Settings | None = None) -> Runnable:
    """Chat model bound to tools, for the conversational `answer` node."""
    return _with_fallbacks(lambda m: m.bind_tools(list(tools)), settings)


def provider_models(settings: Settings | None = None) -> list[BaseChatModel]:
    """Individual provider models (used by the smoke check to test each one in isolation)."""
    return _build_providers(settings or get_settings())
