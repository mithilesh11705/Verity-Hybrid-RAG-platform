from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    max_upload_mb: int = Field(default=25, ge=1, le=200)
    storage_dir: Path = Path("./var/uploads")

    # PostgreSQL
    database_url: str = "postgresql+asyncpg://verity_app:verity_app_dev@localhost:5432/verity"
    database_admin_url: str | None = None
    db_pool_size: int = 10
    db_max_overflow: int = 10

    # Redis / arq
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_default_rpm: int = Field(default=60, ge=1)
    embedding_cache_ttl_seconds: int = 604800  # 7 days
    retrieval_cache_ttl_seconds: int = Field(default=300, ge=0)

    # Embeddings & chunking
    embedding_provider: Literal["bge", "hash"] = "bge"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    chunk_size_tokens: int = Field(default=384, ge=64, le=512)
    chunk_overlap_tokens: int = Field(default=48, ge=0, le=256)

    # Retrieval & reranking
    reranker_provider: Literal["cross_encoder", "lexical"] = "cross_encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidate_k: int = Field(default=15, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1)
    hnsw_ef_search: int = Field(default=64, ge=10, le=500)
    min_evidence_score: float = Field(default=0.15, ge=0.0, le=1.0)

    # OpenRouter LLM generation (free-tier defaults)
    llm_provider: Literal["openrouter", "stub"] = "openrouter"
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "google/gemma-4-31b-it:free"
    openrouter_fallback_model: str = "openrouter/free"
    openrouter_timeout_seconds: float = Field(default=45.0, gt=0.0)
    openrouter_max_retries: int = Field(default=2, ge=0, le=5)
    openrouter_site_url: str = "https://github.com/mithilesh11705/Verity-Hybrid-RAG-platform"
    openrouter_app_name: str = "Verity Hybrid RAG"
    llm_max_output_tokens: int = Field(default=768, ge=64, le=4096)
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.5)
    llm_input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    llm_output_cost_per_1m: float = Field(default=0.0, ge=0.0)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton settings instance."""
    return Settings()
