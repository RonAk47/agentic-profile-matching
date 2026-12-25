"""LLM factory wiring (no network: models are constructed, never invoked)."""

import pytest
from langchain_core.runnables import RunnableWithFallbacks

from matcher.config import Settings
from matcher.llm import LLMConfigError, chat_llm, provider_models


def make(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_no_keys_raises():
    with pytest.raises(LLMConfigError):
        chat_llm(make())


def test_both_providers_groq_first():
    s = make(groq_api_key="x", openrouter_api_key="y")
    names = [type(m).__name__ for m in provider_models(s)]
    assert names == ["ChatGroq", "ChatOpenAI"]
    assert isinstance(chat_llm(s), RunnableWithFallbacks)


def test_single_provider_has_no_fallback_wrapper():
    llm = chat_llm(make(openrouter_api_key="y"))
    assert not isinstance(llm, RunnableWithFallbacks)
