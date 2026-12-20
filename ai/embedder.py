"""Embedder interface + the local Ollama `nomic-embed-text` adapter (plan §7).

`nomic-embed-text` requires task prefixes: documents are embedded as `search_document: <text>`
and queries as `search_query: <text>`. Skipping this measurably hurts retrieval, so the
prefixes are baked in here and callers just say embed_documents / embed_query.

Production defaults to dimension 768 (the Pinecone index must match). Evaluation profiles can
use other dimensions in isolated indexes. Changing embedding spaces requires re-indexing.
"""

from __future__ import annotations

import math
from typing import Protocol

from ollama import Client

from ai.embedding_cache import EmbeddingIdentity
from config import get_settings

Vector = list[float]


def validate_vectors(vectors: list[Vector], *, count: int, dim: int) -> None:
    if not isinstance(vectors, list) or len(vectors) != count:
        raise ValueError("embedding response count does not match input count")
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != dim:
            raise ValueError(f"expected embedding dimension {dim}")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
            raise ValueError("embedding contains non-finite or non-numeric values")
        if not any(value != 0 for value in vector):
            raise ValueError("embedding must have nonzero norm")


class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...

    @property
    def dim(self) -> int: ...


class OllamaEmbedder:
    def __init__(
        self,
        base_url: str,
        model: str,
        dim: int,
        *,
        document_prefix: str = "search_document: ",
        query_prefix: str = "search_query: ",
    ) -> None:
        if type(dim) is not int or dim < 1:
            raise ValueError("embedding dimension must be a positive integer")
        self._client = Client(host=base_url, timeout=300)
        self._model = model
        self._dim = dim
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix
        self._base_url = base_url.rstrip("/")

    @property
    def dim(self) -> int:
        return self._dim

    def document_identity(self) -> EmbeddingIdentity:
        name = self._model if ":" in self._model.rsplit("/", 1)[-1] else f"{self._model}:latest"
        for model in self._client.list().models:
            if model.model == name and model.digest:
                return EmbeddingIdentity(
                    self._base_url,
                    name,
                    model.digest,
                    self.dim,
                    self._document_prefix,
                    self._query_prefix,
                )
        raise ValueError("configured embedding artifact is not installed")

    def _embed(self, inputs: list[str]) -> list[Vector]:
        if not inputs:
            return []
        response = self._client.embed(model=self._model, input=inputs, truncate=False)
        vectors = [list(v) for v in response["embeddings"]]
        validate_vectors(vectors, count=len(inputs), dim=self._dim)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[Vector]:
        return self._embed([f"{self._document_prefix}{t}" for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed([f"{self._query_prefix}{text}"])[0]


def build_embedder() -> Embedder:
    s = get_settings()
    return OllamaEmbedder(base_url=s.ollama_base_url, model=s.embed_model, dim=s.embed_dim)
