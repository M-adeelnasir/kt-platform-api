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

from config import get_settings

Vector = list[float]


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

    @property
    def dim(self) -> int:
        return self._dim

    def _embed(self, inputs: list[str]) -> list[Vector]:
        if not inputs:
            return []
        response = self._client.embed(model=self._model, input=inputs, truncate=False)
        vectors = [list(v) for v in response["embeddings"]]
        if len(vectors) != len(inputs):
            raise ValueError("embedding response count does not match input count")
        for vector in vectors:
            if len(vector) != self._dim:
                raise ValueError(f"expected embedding dimension {self._dim}, got {len(vector)}")
            if not all(math.isfinite(value) for value in vector):
                raise ValueError("embedding contains non-finite values")
            if not any(value != 0 for value in vector):
                raise ValueError("embedding must have nonzero norm")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[Vector]:
        return self._embed([f"{self._document_prefix}{t}" for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed([f"{self._query_prefix}{text}"])[0]


def build_embedder() -> Embedder:
    s = get_settings()
    return OllamaEmbedder(base_url=s.ollama_base_url, model=s.embed_model, dim=s.embed_dim)
