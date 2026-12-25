"""Application settings, loaded from environment variables and `.env`.

All tunables (models, scoring weights, thresholds, paths) live here so behaviour can be
changed without touching code. Secrets are held as `SecretStr` so they never appear in
reprs or logs.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM providers (D6) ---
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(60.0, gt=0)
    llm_max_retries: int = Field(3, ge=0, le=10)

    # --- Free-tier throttling (D6a) ---
    llm_requests_per_second: float = Field(0.5, gt=0)  # ~30 RPM, Groq free-tier ceiling
    max_concurrency: int = Field(3, ge=1, le=10)

    # --- Paths ---
    data_dir: Path = PROJECT_ROOT / "data"

    # --- Round 1 scoring weights (PLAN §4.3); must sum to 1 ---
    w_must: float = 0.45
    w_nice: float = 0.15
    w_exp: float = 0.20
    w_sem: float = 0.20

    # --- Screening thresholds ---
    shortlist_size: int = Field(10, ge=1, le=25)
    hire_threshold: float = 0.75
    borderline_threshold: float = 0.55

    log_level: str = "INFO"

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        total = self.w_must + self.w_nice + self.w_exp + self.w_sem
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.3f}")
        if not 0 < self.borderline_threshold < self.hire_threshold <= 1:
            raise ValueError("Require 0 < borderline_threshold < hire_threshold <= 1")
        return self

    @property
    def resumes_dir(self) -> Path:
        return self.data_dir / "resumes"

    @property
    def jds_dir(self) -> Path:
        return self.data_dir / "jds"

    @property
    def profiles_path(self) -> Path:
        return self.data_dir / "profiles.json"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (cached so `.env` is read once)."""
    return Settings()
