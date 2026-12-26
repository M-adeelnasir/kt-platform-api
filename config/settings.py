"""Application settings, loaded once from the environment via pydantic-settings.

Per plan §12 / non-negotiables: the backend reads env ONLY through this module, and no
real secret values are ever committed (see .env.example). Everything has a safe local
default so the scaffold runs without cloud keys; secrets default to empty and the code
degrades gracefully (e.g. Pinecone runs in an in-memory stub until a key is provided).

Auth note (MVP): the product is single-workspace with NO external auth provider. Every
request resolves the single seeded member. Real auth is deferred to a later phase (plan §3).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App ---
    environment: str = Field(default="development")
    cors_allow_origins: list[str] = Field(default=["http://localhost:3001"])
    # Frontend base URL — OAuth callbacks redirect the browser back here after connecting.
    web_base_url: str = Field(default="http://localhost:3001")

    # --- Postgres (local install for MVP; no pgvector needed) ---
    database_url: str = Field(
        default="postgresql+psycopg://postgres:postgres@localhost:5432/continuity"
    )

    # --- Redis / Celery (local install for MVP) ---
    redis_url: str = Field(default="redis://localhost:6379/0")
    # How often the Celery Beat poller auto-syncs every connected source (seconds).
    sync_poll_seconds: int = Field(default=300)

    # --- Pinecone (one namespace = the workspace) ---
    pinecone_api_key: str = Field(default="")
    pinecone_index_name: str = Field(default="kt")  # dim=768, metric=cosine
    pinecone_host: str = Field(default="")
    # Dev fallback when Pinecone is unreachable: a local file-backed vector store shared by
    # the API and Celery worker. Set a real PINECONE_API_KEY to use Pinecone instead.
    vector_store_path: str = Field(default=".local_vectors")

    # --- AI providers (MVP = local Ollama) ---
    ollama_base_url: str = Field(default="http://localhost:11434")
    llm_model: str = Field(default="qwen2.5:7b")
    structured_output_enabled: bool = True
    llm_num_ctx: int = Field(default=8192)  # do NOT rely on Ollama's small default
    embed_model: str = Field(default="nomic-embed-text:latest")
    embed_dim: int = Field(default=768)
    # Embed "Title: ..." with every chunk. Needs re-imported sources; see ADR 0022.
    embed_titles_enabled: bool = False
    embed_batch_size: int = Field(default=32, ge=1, le=128)
    embed_batch_bytes: int = Field(default=65536, ge=256, le=1048576)
    embed_cache_enabled: bool = False
    embed_cache_model_digest: str = ""
    embed_cache_max_entries: int = Field(default=2048, ge=1, le=100000)
    embed_cache_max_bytes: int = Field(default=16777216, ge=1, le=1073741824)
    embed_cache_ttl_seconds: float = Field(default=900, gt=0, le=86400)

    # Hybrid measured best on the development set (ADR 0016). `dense` remains the rollback.
    retrieval_mode: Literal["dense", "lexical", "hybrid"] = "hybrid"
    retrieval_candidate_k: int = Field(default=40, ge=8, le=500)
    retrieval_rrf_constant: int = Field(default=60, ge=1)
    lexical_max_chunks: int = Field(default=5000, ge=1, le=50000)
    # Above lexical_max_chunks, hybrid either answers from dense search alone or returns 503.
    lexical_overflow: Literal["dense", "fail"] = "dense"
    # Process-local BM25 index reuse, in total indexed chunks; zero rebuilds for each question.
    lexical_cache_max_chunks: int = Field(default=20000, ge=0, le=200000)
    search_context_enabled: bool = False  # BM25 title + explicit Markdown section headers
    search_context_max_documents: int = Field(default=128, ge=1, le=512)
    search_context_max_markdown_characters: int = Field(default=100000, ge=1, le=500000)
    context_budget_enabled: bool = False
    parent_expansion_enabled: bool = False
    context_max_bytes: int = Field(default=16384, ge=256, le=100000)
    context_max_chunks: int = Field(default=12, ge=1, le=32)
    context_max_parent_children: int = Field(default=64, ge=2, le=128)
    repository_max_active_sources: int = Field(default=8, ge=1, le=32)
    rerank_enabled: bool = False
    # The manifest in this directory selects one of the reviewed models in ai/reranker.py.
    rerank_model_path: str = ".models/reranker/gte-modernbert-base"
    rerank_runtime: Literal["onnxruntime", "openvino"] = "openvino"
    rerank_candidate_k: int = Field(default=10, ge=8, le=200)
    rerank_batch_size: int = Field(default=1, ge=1, le=32)
    rerank_threads: int = Field(default=2, ge=1, le=8)
    rerank_timeout_seconds: float = Field(default=30.0, gt=0, le=300)
    verification_enabled: bool = False
    # reject: no answer unless every claim is supported. report: answer, with each result shown.
    verification_mode: Literal["reject", "report"] = "reject"
    verification_model_path: str = ".models/nli/deberta-v3-xsmall"
    verification_threads: int = Field(default=2, ge=1, le=8)
    verification_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    verification_entailment_threshold: float = Field(default=0.98, ge=0.5, le=1)
    verification_contradiction_threshold: float = Field(default=0.95, ge=0.5, le=1)
    verification_margin: float = Field(default=0.15, ge=0, le=1)

    @model_validator(mode="after")
    def validate_retrieval_options(self) -> Settings:
        if (
            self.embed_cache_enabled
            and re.fullmatch(r"[0-9a-f]{64}", self.embed_cache_model_digest) is None
        ):
            raise ValueError("embedding cache requires an exact local model artifact digest")
        if self.search_context_enabled and self.retrieval_mode == "dense":
            raise ValueError("search context headers require lexical or hybrid retrieval")
        if (
            self.rerank_enabled
            and self.retrieval_mode == "hybrid"
            and self.rerank_candidate_k > self.retrieval_candidate_k
        ):
            raise ValueError("hybrid branch budget must cover rerank_candidate_k")
        return self

    # --- Hosted-model upgrade (leave blank until plan §17 trigger) ---
    openai_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")

    # --- Connector secrets ---
    token_encryption_key: str = Field(default="")
    github_client_id: str = Field(default="")
    github_client_secret: str = Field(default="")
    github_redirect_uri: str = Field(default="http://localhost:8000/connectors/github/callback")

    # Google OAuth (Drive + Docs + Gmail). One consent covers all scopes.
    google_client_id: str = Field(default="")
    google_client_secret: str = Field(default="")
    google_redirect_uri: str = Field(default="http://localhost:8000/connectors/google/callback")

    # Atlassian OAuth (Jira + Confluence). 3LO; one consent covers both products.
    atlassian_client_id: str = Field(default="")
    atlassian_client_secret: str = Field(default="")
    atlassian_redirect_uri: str = Field(
        default="http://localhost:8000/connectors/atlassian/callback"
    )

    # Microsoft 365 OAuth (Azure AD). One consent covers Outlook mail + OneDrive/SharePoint
    # files + Teams messages. tenant_id "common" allows any org; set a specific tenant for
    # single-org apps. Some scopes (channel messages) require admin consent in Azure.
    microsoft_client_id: str = Field(default="")
    microsoft_client_secret: str = Field(default="")
    microsoft_tenant_id: str = Field(default="common")
    microsoft_redirect_uri: str = Field(
        default="http://localhost:8000/connectors/microsoft/callback"
    )

    # --- Object storage (Supabase Storage S3-compatible / R2 / S3) ---
    storage_endpoint: str = Field(default="")
    storage_region: str = Field(default="")
    storage_access_key_id: str = Field(default="")
    storage_secret_access_key: str = Field(default="")
    storage_bucket: str = Field(default="")

    # --- Observability ---
    sentry_dsn: str = Field(default="")

    @property
    def pinecone_enabled(self) -> bool:
        return bool(self.pinecone_api_key)

    @property
    def google_enabled(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    @property
    def github_enabled(self) -> bool:
        return bool(self.github_client_id and self.github_client_secret)

    @property
    def atlassian_enabled(self) -> bool:
        return bool(self.atlassian_client_id and self.atlassian_client_secret)

    @property
    def microsoft_enabled(self) -> bool:
        return bool(self.microsoft_client_id and self.microsoft_client_secret)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton. Use this everywhere; never read os.environ directly."""
    return Settings()
