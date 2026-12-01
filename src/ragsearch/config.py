from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration, read from environment variables or a `.env` file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    # Local, multilingual embedding model (384 dimensions, runs on CPU).
    embedding_model: str = "intfloat/multilingual-e5-small"

    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Text-search configuration used for the keyword half of hybrid search.
    # "simple" works for any language; "portuguese"/"english" add stemming.
    fts_config: str = "simple"

    # Answer generation (only needed for `ask`).
    claude_model: str = "claude-opus-5-5"
    claude_effort: str = "medium"
    claude_max_tokens: int = 16000


@lru_cache
def get_settings() -> Settings:
    return Settings()
