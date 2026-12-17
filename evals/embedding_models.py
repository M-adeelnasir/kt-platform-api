"""Dated evaluation profiles. The production provider keeps its Nomic defaults.

Profiles are hypotheses for measurement, not approved production model choices.
"""

from __future__ import annotations

from dataclasses import dataclass

from ollama import Client

from ai.embedder import OllamaEmbedder


@dataclass(frozen=True)
class EmbeddingProfile:
    model: str
    dimensions: int
    document_prefix: str
    query_prefix: str
    source: str

    def build(self, base_url: str) -> OllamaEmbedder:
        return OllamaEmbedder(
            base_url,
            self.model,
            self.dimensions,
            document_prefix=self.document_prefix,
            query_prefix=self.query_prefix,
        )


PROFILES = {
    "nomic": EmbeddingProfile(
        "nomic-embed-text:latest",
        768,
        "search_document: ",
        "search_query: ",
        "https://ollama.com/library/nomic-embed-text",
    ),
    "qwen3-0.6b": EmbeddingProfile(
        "qwen3-embedding:0.6b",
        1024,
        "",
        "Instruct: Given a developer question, retrieve source code passages "
        "that answer the question."
        "\nQuery: ",
        "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
    ),
}


def model_resources(base_url: str, model: str) -> dict[str, int | str | None]:
    """Artifact and post-run residency, not peak memory or operating-system RSS."""
    client = Client(host=base_url, timeout=10)
    resources: dict[str, int | str | None] = {}
    for installed in client.list().models:
        if installed.model == model:
            resources["artifact_bytes"] = (
                int(installed.size) if installed.size is not None else None
            )
            resources["quantization"] = (
                installed.details.quantization_level if installed.details else None
            )
    for running in client.ps().models:
        if running.model == model:
            resources["resident_bytes_after_run"] = (
                int(running.size) if running.size is not None else None
            )
            resources["vram_bytes_after_run"] = (
                int(running.size_vram) if running.size_vram is not None else None
            )
            resources["runtime_context_length"] = running.context_length
    return resources
