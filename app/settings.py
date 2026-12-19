"""Service configuration, loaded from environment variables (and a local `.env` in development).

Every secret is a `SecretStr` so it never shows up in logs, reprs or error messages.
Optional keys stay optional until the milestone that needs them;
`/readyz` reports which are missing.
"""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Service
    app_name: str = "BusyAI"
    environment: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    service_api_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    admin_api_key: SecretStr | None = None

    # Models (fallback order: Gemini -> Groq -> OpenRouter)
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    # Database (Neon Postgres, pooled connection string)
    database_url: SecretStr | None = None
    db_connect_timeout_s: float = Field(default=10.0, gt=0)
    db_pool_max_size: int = Field(default=5, ge=1)
    run_migrations: bool = True
    # A separate database for integration tests and evals; never the production one.
    test_database_url: SecretStr | None = None

    # Knowledge base and retrieval
    kb_dir: Path = Path("data/kb")
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    fastembed_cache_dir: Path | None = None
    preload_embeddings: bool = False
    chunk_max_tokens: int = Field(default=500, ge=50)
    chunk_overlap_tokens: int = Field(default=60, ge=0)
    retrieval_top_k: int = Field(default=5, ge=1)
    retrieval_candidates: int = Field(default=20, ge=1)
    # Tools: "live" uses ECB rates from Frankfurter; "fixture" uses data/mock/fx_rates.json.
    fx_mode: Literal["live", "fixture"] = "live"

    # Abstain rule: below this best cosine similarity the agent says "not enough information".
    abstain_similarity: float = Field(default=0.55, ge=0, le=1)

    # Observability
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://jp.cloud.langfuse.com"

    @field_validator(
        "admin_api_key",
        "gemini_api_key",
        "groq_api_key",
        "openrouter_api_key",
        "database_url",
        "test_database_url",
        "langfuse_public_key",
        "langfuse_secret_key",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """`KEY=` in .env means "not set", not an empty secret."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("service_api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        """Accept a comma-separated string, e.g. SERVICE_API_KEYS=key1,key2."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @property
    def configured_models(self) -> list[str]:
        """Providers with a key set, in fallback order."""
        chain = [
            ("gemini", self.gemini_api_key),
            ("groq", self.groq_api_key),
            ("openrouter", self.openrouter_api_key),
        ]
        return [name for name, key in chain if key is not None and key.get_secret_value()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
