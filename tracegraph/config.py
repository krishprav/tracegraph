"""Runtime configuration loaded from environment variables with safe local defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Application settings for TraceGraph."""

    app_name: str = "tracegraph"
    checkpoint_db_path: str = "tracegraph_checkpoints.sqlite3"
    database_url: str | None = None
    embedding_provider: str = "local"
    embedding_dimensions: int = 384
    openai_api_key: str | None = None
    openai_embedding_model: str = "text-embedding-3-small"
    gemini_api_key: str | None = None
    gemini_embedding_model: str = "text-embedding-004"
    chunk_max_tokens: int = 120
    chunk_overlap_tokens: int = 24
    rrf_k: int = 60
    max_graph_steps: int = 12
    approval_secret: str = "tracegraph-local-dev-secret"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            checkpoint_db_path=os.getenv(
                "TRACEGRAPH_CHECKPOINT_DB", "tracegraph_checkpoints.sqlite3"
            ),
            database_url=os.getenv("DATABASE_URL"),
            embedding_provider=os.getenv("TRACEGRAPH_EMBEDDING_PROVIDER", "local"),
            embedding_dimensions=int(os.getenv("TRACEGRAPH_EMBEDDING_DIM", "384")),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
            openai_embedding_model=os.getenv(
                "TRACEGRAPH_OPENAI_EMBED_MODEL", "text-embedding-3-small"
            ),
            gemini_api_key=os.getenv("GEMINI_API_KEY"),
            gemini_embedding_model=os.getenv(
                "TRACEGRAPH_GEMINI_EMBED_MODEL", "text-embedding-004"
            ),
            chunk_max_tokens=int(os.getenv("TRACEGRAPH_CHUNK_MAX_TOKENS", "120")),
            chunk_overlap_tokens=int(os.getenv("TRACEGRAPH_CHUNK_OVERLAP_TOKENS", "24")),
            rrf_k=int(os.getenv("TRACEGRAPH_RRF_K", "60")),
            max_graph_steps=int(os.getenv("TRACEGRAPH_MAX_GRAPH_STEPS", "12")),
            approval_secret=os.getenv(
                "TRACEGRAPH_APPROVAL_SECRET", "tracegraph-local-dev-secret"
            ),
        )
