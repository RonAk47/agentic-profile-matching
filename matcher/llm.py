"""Chat models from the configured providers, in `LLM_PROVIDERS` order, each a fallback
for the one before it.

Fallbacks are applied after `bind_tools` / `with_structured_output`, because the
wrapped Runnable no longer has those methods.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from matcher.config import Settings, get_settings
from matcher.llm_monitor import ProviderMonitor, TimedRateLimiter

logger = logging.getLogger(__name__)


PROVIDER_NAMES = {
    "chat-google-generative-ai": "gemini",
    "groq-chat": "groq",
    "openai-chat": "openrouter",
}


class LLMConfigError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _rate_limiter(requests_per_second: float) -> TimedRateLimiter:
    # One limiter per process: it throttles our own request rate across all nodes,
    # including parallel Round 2 branches.
    return TimedRateLimiter(
        requests_per_second=requests_per_second, check_every_n_seconds=0.1, max_bucket_size=3
    )


def _build_providers(settings: Settings) -> list[BaseChatModel]:
    """Return configured chat models in `settings.provider_order`."""
    limiter = _rate_limiter(settings.llm_requests_per_second)
    common = {
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout_seconds,
        "max_retries": settings.llm_max_retries,
        "rate_limiter": limiter,
    }
    providers: list[BaseChatModel] = []

    for name in settings.provider_order:
        if name == "gemini" and settings.google_api_key:
            from langchain_google_genai import ChatGoogleGenerativeAI

            providers.append(
                ChatGoogleGenerativeAI(
                    model=settings.gemini_model, google_api_key=settings.google_api_key, **common
                )
            )
        elif name == "groq" and settings.groq_api_key:
            from langchain_groq import ChatGroq

            providers.append(
                ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, **common)
            )
        elif name == "openrouter" and settings.openrouter_api_key:
            from langchain_openai import ChatOpenAI

            providers.append(
                ChatOpenAI(
                    model=settings.openrouter_model,
                    api_key=settings.openrouter_api_key,
                    base_url=settings.openrouter_base_url,
                    default_headers={"X-Title": "agentic-profile-matching"},
                    **common,
                )
            )

    if not providers:
        raise LLMConfigError(
            "No LLM provider configured: set GOOGLE_API_KEY, GROQ_API_KEY and/or "
            f"OPENROUTER_API_KEY for a provider listed in LLM_PROVIDERS ({settings.llm_providers})"
        )
    return providers


def _monitored(
    models: list[BaseChatModel], configure: Callable[[BaseChatModel], Runnable]
) -> list[Runnable]:
    names = [PROVIDER_NAMES.get(m._llm_type, m._llm_type) for m in models]
    return [
        configure(model).with_config(
            callbacks=[
                ProviderMonitor(
                    name,
                    getattr(model, "model_name", None) or getattr(model, "model", "-"),
                    position,
                    names[position] if position < len(names) else None,
                )
            ]
        )
        for position, (name, model) in enumerate(zip(names, models, strict=True), start=1)
    ]


def _with_fallbacks(
    configure: Callable[[BaseChatModel], Runnable], settings: Settings | None = None
) -> Runnable:
    settings = settings or get_settings()
    primary, *fallbacks = _monitored(_build_providers(settings), configure)
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def chat_llm(settings: Settings | None = None) -> Runnable:
    return _with_fallbacks(lambda m: m, settings)


def _structured(model: BaseChatModel, schema: type[BaseModel]) -> Runnable:
    # Gemini's constrained decoder rejects our nested, bounded schemas ("too many states").
    # Tool calling sends the same schema without that limit; Pydantic still validates.
    if model._llm_type == "chat-google-generative-ai":
        return model.with_structured_output(schema, method="function_calling")
    return model.with_structured_output(schema)


def structured_llm(schema: type[BaseModel], settings: Settings | None = None) -> Runnable:
    """Chat model whose output is parsed and validated into `schema` (D5)."""
    return _with_fallbacks(lambda m: _structured(m, schema), settings)


def tool_llm(tools: Sequence[Any], settings: Settings | None = None) -> Runnable:
    """Chat model bound to tools, for the conversational `answer` node."""
    return _with_fallbacks(lambda m: m.bind_tools(list(tools)), settings)


def provider_models(settings: Settings | None = None) -> list[BaseChatModel]:
    """Each provider on its own, for the smoke check."""
    return _build_providers(settings or get_settings())
