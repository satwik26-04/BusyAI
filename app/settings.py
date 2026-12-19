"""Service configuration, loaded from environment variables (and a local `.env` in development).

Every secret is a `SecretStr` so it never shows up in logs, reprs or error messages.
Optional keys stay optional until the milestone that needs them;
`/readyz` reports which are missing.
"""

from datetime import UTC, datetime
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
    # Reviewers as "name:key" pairs, e.g. REVIEWER_KEYS=alice:k1,bob:k2. The name goes in the audit log.
    reviewer_keys: Annotated[list[SecretStr], NoDecode] = Field(default_factory=list)
    # Until this moment the reviewer pages are open to everyone (as "Guest reviewer"), so the
    # public can try the whole flow; afterwards a reviewer key is required again. The approvals
    # API always needs a key. Set to a past date to close early, or later to extend.
    # 25 days from launch (20 Dec 2026): 14 Jan 2027 00:00 IST.
    open_review_until: datetime | None = datetime(2027, 1, 13, 18, 30, tzinfo=UTC)
    # Optional Discord or Slack incoming webhook, pinged when a run waits for a person.
    review_webhook_url: SecretStr | None = None
    public_base_url: str = "http://127.0.0.1:8000"

    # Rate limits ("N/second|minute|hour|day"), per API key or client address
    rate_limit_enabled: bool = True
    rate_limit_requests: str = "10/minute"
    rate_limit_login: str = "10/minute"
    rate_limit_default: str = "120/minute"
    rate_limit_demo: str = "6/minute"

    # Public live demo at /demo (no key needed; runs are labelled "demo" and never create POs)
    demo_enabled: bool = True
    demo_daily_limit: int = Field(default=150, ge=0)

    # Models (fallback order: Gemini -> Groq -> OpenRouter)
    gemini_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    # Model ids. Free models change often; these are all overridable.
    # flash-lite: the free tier of the full flash model allows only ~20 requests a day.
    gemini_model: str = "gemini-flash-lite-latest"
    groq_model: str = "openai/gpt-oss-120b"
    openrouter_models: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["z-ai/glm-5.3:free", "google/gemma-4-31b-it:free"]
    )
    ollama_base_url: str | None = None  # e.g. http://localhost:11434 for local dev and evals
    ollama_model: str = "qwen3:8b"
    # Order of providers for drafting; the judge prefers a different family (see app/llm).
    llm_chain: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["gemini", "groq", "openrouter", "ollama"]
    )
    llm_timeout_s: float = Field(default=60.0, gt=0)
    llm_retries: int = Field(default=3, ge=1)

    # Agent limits and routing (thresholds mirror data/kb/approval-matrix.md)
    max_tool_steps: int = Field(default=8, ge=1)
    max_tokens_per_run: int = Field(default=60_000, ge=1000)
    auto_approval_limit_eur: float = 10_000
    groundedness_threshold: float = Field(default=0.8, ge=0, le=1)

    # Database (Neon Postgres, pooled connection string)
    database_url: SecretStr | None = None
    db_connect_timeout_s: float = Field(default=10.0, gt=0)
    db_pool_max_size: int = Field(default=10, ge=1)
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
        "review_webhook_url",
        "gemini_api_key",
        "groq_api_key",
        "openrouter_api_key",
        "database_url",
        "test_database_url",
        "langfuse_public_key",
        "langfuse_secret_key",
        "open_review_until",
        mode="before",
    )
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """`KEY=` in .env means "not set", not an empty secret."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "service_api_keys", "reviewer_keys", "openrouter_models", "llm_chain", mode="before"
    )
    @classmethod
    def _split_keys(cls, value: object) -> object:
        """Accept comma-separated strings, e.g. SERVICE_API_KEYS=key1,key2."""
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return value

    @property
    def configured_models(self) -> list[str]:
        """Providers that can be used, in fallback order (llm_chain)."""
        keys = {
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
            "openrouter": self.openrouter_api_key,
        }
        out = []
        for name in self.llm_chain:
            if name == "ollama":
                if self.ollama_base_url:
                    out.append(name)
            elif (key := keys.get(name)) is not None and key.get_secret_value():
                out.append(name)
        return out

    def review_is_open(self, now: datetime | None = None) -> bool:
        until = self.open_review_until
        if until is None:
            return False
        if until.tzinfo is None:
            until = until.replace(tzinfo=UTC)
        return (now or datetime.now(UTC)) < until

    @property
    def reviewers(self) -> dict[str, str]:
        """key -> reviewer name. Entries without a name are called "reviewer"."""
        out = {}
        for entry in self.reviewer_keys:
            raw = entry.get_secret_value()
            name, sep, key = raw.partition(":")
            if not sep:
                name, key = "reviewer", raw
            if key:
                out[key] = name.strip() or "reviewer"
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
