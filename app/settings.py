"""Service configuration, loaded from environment variables (and a local `.env` in development).

Every secret is a `SecretStr` so it never shows up in logs, reprs or error messages.
Optional keys stay optional until the milestone that needs them;
`/readyz` reports which are missing.
"""

from functools import lru_cache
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

    # Models (fallback order: Gemini -> Groq -> OpenRouter)
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    # Database (Neon Postgres, pooled connection string)
    database_url: SecretStr | None = None
    db_connect_timeout_s: float = Field(default=10.0, gt=0)

    # Observability
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://jp.cloud.langfuse.com"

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
