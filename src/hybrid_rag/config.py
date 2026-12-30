from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_DIM = 1024  # fixed by the halfvec(1024) column in schema.sql


class MissingKeyError(RuntimeError):
    """An API key is needed and there is none. The message says what to set."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,  # `VOYAGE_API_KEY=`, as in .env.example, means no key
        extra="ignore",
    )

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    provider: Literal["voyage", "offline"] = "voyage"
    voyage_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    embedding_model: str = "voyage-4"
    rerank_model: str = "rerank-3"
    answer_model: str = "claude-opus-5-6"
    answer_effort: Literal["low", "medium", "high"] = "medium"

    # Every request is served as this tenant until sign-in exists; clients cannot choose it.
    tenant_id: int = 1

    chunk_max_chars: int = 2000
    candidates: int = 50
    top_k: int = 20
    rrf_k: int = 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
