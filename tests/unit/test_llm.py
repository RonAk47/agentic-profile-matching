"""LLM factory wiring (no network: models are constructed, never invoked)."""

import pytest
from langchain_core.runnables import RunnableWithFallbacks

from matcher.config import Settings
from matcher.llm import LLMConfigError, chat_llm, provider_models, structured_llm
from matcher.schemas import DeepAnalysisBatch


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


def test_gemini_is_first_by_default():
    s = make(google_api_key="g", groq_api_key="x", openrouter_api_key="y")
    names = [type(m).__name__ for m in provider_models(s)]
    assert names == ["ChatGoogleGenerativeAI", "ChatGroq", "ChatOpenAI"]


def test_provider_order_is_configurable():
    s = make(google_api_key="g", groq_api_key="x", llm_providers="groq, gemini")
    names = [type(m).__name__ for m in provider_models(s)]
    assert names == ["ChatGroq", "ChatGoogleGenerativeAI"]


def test_gemini_structured_output_uses_tool_calling():
    llm = structured_llm(DeepAnalysisBatch, make(google_api_key="g"))
    assert "tools" in llm.first.kwargs
    assert (
        "response_format"
        in structured_llm(DeepAnalysisBatch, make(openrouter_api_key="y")).first.kwargs
    )


def test_single_provider_has_no_fallback_wrapper():
    llm = chat_llm(make(openrouter_api_key="y"))
    assert not isinstance(llm, RunnableWithFallbacks)
