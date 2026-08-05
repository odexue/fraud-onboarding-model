"""Runtime configuration loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    mlflow_tracking_uri: str = "http://localhost:5555"
    mlflow_experiment_name: str = "fraud_onboarding"

    tracing_enabled: bool = True

    model_name: str = "fraud_onboarding"
    model_alias: str = "champion"
    challenger_alias: str = "challenger"
    previous_alias: str = "previous"

    api_bearer_token: str = "change-me-in-production"
    max_batch_size: int = Field(default=500, ge=1, le=10_000)

    review_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    reject_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    cost_fn: float = 1000.0
    cost_fp_review: float = 10.0
    cost_fp_reject: float = 200.0

    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
