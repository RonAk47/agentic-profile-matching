"""Settings validation: bad weights/thresholds must fail fast at startup."""

import pytest
from pydantic import ValidationError

from matcher.config import Settings


def make(**overrides) -> Settings:
    # _env_file=None isolates tests from the developer's real .env file.
    return Settings(_env_file=None, **overrides)


def test_defaults_are_valid():
    s = make()
    assert s.w_must + s.w_nice + s.w_exp + s.w_sem == pytest.approx(1.0)
    assert s.resumes_dir == s.data_dir / "resumes"


def test_weights_must_sum_to_one():
    with pytest.raises(ValidationError, match=r"sum to 1\.0"):
        make(w_must=0.9)


@pytest.mark.parametrize(("borderline", "hire"), [(0.8, 0.75), (0.0, 0.75), (0.5, 1.2)])
def test_threshold_ordering(borderline, hire):
    with pytest.raises(ValidationError, match="threshold"):
        make(borderline_threshold=borderline, hire_threshold=hire)


def test_secrets_not_in_repr():
    s = make(groq_api_key="gsk_secret_value")
    assert "gsk_secret_value" not in repr(s)


def test_provider_list_is_normalised():
    s = Settings(_env_file=None, llm_providers=" Groq,gemini,groq ")
    assert s.provider_order == ["groq", "gemini"]


@pytest.mark.parametrize("value", ["", "groq,anthropic", " , "])
def test_provider_list_rejects_bad_values(value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_providers=value)
