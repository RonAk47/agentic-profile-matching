"""Settings from env vars and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWN_PROVIDERS = ("gemini", "groq", "openrouter")


class StorageSettings(BaseSettings):
    # Used by the MCP server on its own, so it never loads the LLM keys.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = PROJECT_ROOT / "data"

    max_file_bytes: int = Field(5_000_000, gt=0)  # reject before parsing
    max_docx_uncompressed_bytes: int = Field(50_000_000, gt=0)  # zip-bomb guard
    max_pdf_pages: int = Field(20, ge=1)
    max_text_chars: int = Field(50_000, ge=1_000)  # extracted text is truncated past this
    low_quality_threshold: float = Field(0.5, ge=0.0, le=1.0)  # see loaders.text_quality
    max_report_bytes: int = Field(1_000_000, gt=0)
    search_max_results: int = Field(20, ge=1, le=100)

    batch_max_files: int = Field(100, ge=1, le=1_000)
    batch_concurrency: int = Field(4, ge=1, le=32)
    batch_max_chars: int = Field(500_000, ge=1_000)  # total resume text in one response

    watch_poll_seconds: float = Field(1.0, ge=0.05, le=60)
    watch_settle_seconds: float = Field(2.0, ge=0, le=60)  # unchanged this long = fully copied
    watch_max_seconds: float = Field(50.0, gt=0, le=600)  # keep under the client's timeout

    log_level: str = "INFO"

    @property
    def resumes_dir(self) -> Path:
        return self.data_dir / "resumes"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def candidate_db_path(self) -> Path:
        return self.data_dir / "candidates.sqlite"


class Settings(StorageSettings):
    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    # Priority order; providers without a key are skipped.
    llm_providers: str = "gemini,groq,openrouter"
    gemini_model: str = "gemini-3.5-flash-lite"
    groq_model: str = "openai/gpt-oss-120b"
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_temperature: float = Field(0.0, ge=0.0, le=2.0)
    llm_timeout_seconds: float = Field(60.0, gt=0)
    llm_max_retries: int = Field(3, ge=0, le=10)

    llm_requests_per_second: float = Field(0.5, gt=0)  # ~30 RPM, Groq free-tier ceiling
    max_concurrency: int = Field(3, ge=1, le=10)
    # Candidates reviewed per Round 2 LLM call; fewer calls, but bigger prompts.
    analysis_batch_size: int = Field(5, ge=1, le=25)

    mcp_startup_timeout_seconds: float = Field(20.0, gt=0, le=120)
    mcp_call_timeout_seconds: float = Field(60.0, gt=0, le=900)

    # Watch the resume folder while the app runs, and index new files as they arrive.
    auto_refresh: bool = True

    checkpoint_retention_days: int = Field(30, ge=1, le=3650)

    max_jd_chars: int = Field(20_000, ge=500)

    w_must: float = 0.45
    w_nice: float = 0.15
    w_exp: float = 0.20
    w_sem: float = 0.20

    shortlist_size: int = Field(10, ge=1, le=25)
    hire_threshold: float = 0.75
    borderline_threshold: float = 0.55

    @field_validator("llm_providers")
    @classmethod
    def _check_providers(cls, value: str) -> str:
        names = [n.strip().lower() for n in value.split(",") if n.strip()]
        unknown = sorted(set(names) - set(KNOWN_PROVIDERS))
        if not names or unknown:
            raise ValueError(f"LLM_PROVIDERS must list some of {KNOWN_PROVIDERS}, got {value!r}")
        return ",".join(dict.fromkeys(names))

    @property
    def provider_order(self) -> list[str]:
        return self.llm_providers.split(",")

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        total = self.w_must + self.w_nice + self.w_exp + self.w_sem
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0, got {total:.3f}")
        if not 0 < self.borderline_threshold < self.hire_threshold <= 1:
            raise ValueError("Require 0 < borderline_threshold < hire_threshold <= 1")
        if self.mcp_call_timeout_seconds <= self.watch_max_seconds:
            raise ValueError("MCP_CALL_TIMEOUT_SECONDS must be above WATCH_MAX_SECONDS")
        return self

    @property
    def jds_dir(self) -> Path:
        return self.data_dir / "jds"

    @property
    def profiles_path(self) -> Path:
        return self.data_dir / "profiles.json"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def llm_cache_path(self) -> Path:
        return self.data_dir / "llm_cache.sqlite"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.sqlite"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings singleton (cached so `.env` is read once)."""
    return Settings()
