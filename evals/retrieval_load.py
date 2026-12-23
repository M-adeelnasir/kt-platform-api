"""Retrieval latency through the live `ai.rag.retrieve` path on a disposable PostgreSQL database.

KT_TEST_DATABASE_URL must name a loopback `kt_test_` database, as for the integration tests.
Vectors come from a fixed stand-in, so query-embedding time, vector-service time, reranking, and
generation are excluded and must be added from their own measurements.

DATABASE_URL=$KT_TEST_DATABASE_URL uv run python -m evals.retrieval_load --output report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.schema import CreateSchema, DropSchema

from ai.lexical_cache import LexicalIndexCache
from ai.rag import retrieve
from ai.retrieval import RetrievalMode
from alembic import command
from config.integration import IntegrationSettings
from config.settings import Settings
from data.models import Chunk, Document, KnowledgeBase, Source, Workspace
from evals.developer import DEFAULT_DATASET
from evals.developer_dataset import DeveloperDataset, build_passages
from vector.client import VectorMatch

SIZES = (500, 2500, 5000)
WARM_REQUESTS = 40
COLD_REQUESTS = 5


class StandInEmbedder:
    dim = 1

    def embed_query(self, text: str) -> list[float]:
        return [1.0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] for _ in texts]


class StandInStore:
    """Returns fixed current chunk IDs so hydration cost is realistic."""

    def __init__(self, ids: list[uuid.UUID]) -> None:
        self.ids = ids

    def query(self, namespace: str, vector: list[float], *, top_k: int, **_: object) -> object:
        return [VectorMatch(str(c), 1.0 - i / 1000, {}) for i, c in enumerate(self.ids[:top_k])]


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile."""
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def summary(values: list[float]) -> dict[str, float | int]:
    return {
        "requests": len(values),
        "p50_ms": round(percentile(values, 0.5), 2),
        "p95_ms": round(percentile(values, 0.95), 2),
        "max_ms": round(max(values), 2),
    }


def measure(
    engine: Engine, size: int, passages: list[str], questions: list[str]
) -> dict[str, object]:
    sessions = sessionmaker(bind=engine, expire_on_commit=False)
    workspace_id, kb_id, source_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    chunk_ids = [uuid.uuid4() for _ in range(size)]
    with sessions.begin() as session:
        session.add(Workspace(id=workspace_id, name="load", pinecone_namespace=workspace_id.hex))
        session.flush()
        session.add(KnowledgeBase(id=kb_id, workspace_id=workspace_id, subject_person_name="load"))
        session.flush()
        session.add(
            Source(id=source_id, workspace_id=workspace_id, knowledge_base_id=kb_id, type="upload")
        )
        session.flush()
        documents = [uuid.uuid4() for _ in range(math.ceil(size / 5))]
        session.add_all(
            Document(
                id=d, workspace_id=workspace_id, source_id=source_id, external_id=str(d), title="t"
            )
            for d in documents
        )
        session.flush()
        session.add_all(
            Chunk(
                id=c,
                workspace_id=workspace_id,
                document_id=documents[i // 5],
                ordinal=i % 5,
                # Repeated passages carry a unique token, so vocabulary grows with the corpus.
                text=f"{passages[i % len(passages)]} item_{i}",
            )
            for i, c in enumerate(chunk_ids)
        )
    with engine.begin() as connection:
        # Freshly loaded tables have no planner statistics; autovacuum maintains them in service.
        connection.execute(text("ANALYZE"))
    store = StandInStore(chunk_ids)
    results: dict[str, object] = {}

    def run(mode: RetrievalMode, question: str) -> float:
        with sessions() as session:
            workspace = session.get(Workspace, workspace_id)
            assert workspace is not None
            started = perf_counter()
            hits = retrieve(
                session, workspace=workspace, knowledge_base_id=kb_id, query=question, mode=mode
            )
            elapsed = (perf_counter() - started) * 1000
        if len(hits) != 8:
            raise RuntimeError("load run returned an unexpected number of passages")
        return elapsed

    def warm(mode: RetrievalMode, workers: int) -> dict[str, float | int]:
        batch = [questions[i % len(questions)] for i in range(WARM_REQUESTS)]
        with ThreadPoolExecutor(workers) as pool:
            return summary(list(pool.map(lambda q: run(mode, q), batch)))

    settings = Settings(_env_file=None, lexical_max_chunks=max(SIZES))
    cache = LexicalIndexCache(settings.lexical_cache_max_chunks)
    with (
        patch("ai.rag.get_settings", lambda: settings),
        patch("ai.rag.get_embedder", StandInEmbedder),
        patch("ai.rag.get_vector_store", lambda: store),
    ):
        with patch("ai.rag.get_lexical_cache", lambda: LexicalIndexCache(0)):
            results["hybrid_index_rebuilt"] = summary(
                [run("hybrid", questions[i % len(questions)]) for i in range(COLD_REQUESTS)]
            )
        with patch("ai.rag.get_lexical_cache", lambda: cache):
            run("dense", questions[0])
            run("hybrid", questions[0])
            for workers in (1, 4):
                results[f"dense_c{workers}"] = warm("dense", workers)
                results[f"hybrid_index_cached_c{workers}"] = warm("hybrid", workers)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    url = IntegrationSettings().database_url()
    if url is None:
        raise SystemExit("set KT_TEST_DATABASE_URL to a disposable kt_test_ database")
    dataset = DeveloperDataset.model_validate_json(DEFAULT_DATASET.read_text(encoding="utf-8"))
    passages = [p.text for p in build_passages(dataset)]
    questions = [q.question for q in dataset.questions if q.split == "dev"]
    schema = "kt_load_" + uuid.uuid4().hex
    admin = create_engine(url)
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with admin.begin() as connection:
            connection.execute(CreateSchema(schema))
            server = str(connection.scalar(text("SHOW server_version")))
        with engine.begin() as connection:
            config = Config("alembic.ini")
            config.attributes["connection"] = connection
            command.upgrade(config, "head")
        report = {str(n): measure(engine, n, passages, questions) for n in SIZES}
    finally:
        engine.dispose()
        with admin.begin() as connection:
            connection.execute(DropSchema(schema, cascade=True, if_exists=True))
        admin.dispose()
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "scope": "ai.rag.retrieve on local PostgreSQL",
        "excluded": ["query embedding", "vector service", "reranking", "generation", "HTTP"],
        "corpus": "frozen developer passages repeated to size, one unique token each",
        "planner_statistics": "ANALYZE after load",
        "postgres": server,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "chunks": report,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
