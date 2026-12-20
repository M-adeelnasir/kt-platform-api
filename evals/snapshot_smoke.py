"""Real Git -> isolated SQLite -> configured embeddings -> live retrieval -> original source.

No production DB/vector writes and no answer generation. This is a functional
smoke report, not a retrieval-quality benchmark or a PostgreSQL deployment test.
uv run python -m evals.snapshot_smoke --output snapshot-smoke.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from sqlalchemy import JSON, MetaData, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session

from ai.code_chunking import AST_POLICY, WORD_POLICY
from ai.rag import retrieve
from config import get_settings
from config.settings import Settings
from core.provenance import verified_sources
from core.repository_ingest import publish_snapshot
from core.repository_snapshot import capture_repository
from data.db import Base
from data.models import KnowledgeBase, Source, Workspace
from evals.embedding_models import PROFILES
from evals.retrieval import _digest, _git_output
from vector.client import InMemoryVectorStore


def implementation_hash(root: Path) -> str:
    paths = [root / "pyproject.toml", root / "uv.lock"]
    for directory in (
        "ai",
        "app",
        "core",
        "data",
        "config",
        "vector",
        "evals",
        "scripts",
        "alembic",
    ):
        paths.extend((root / directory).rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repository-key", default="kt-platform-api")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--include", action="append")
    parser.add_argument("--chunking-policy", choices=[WORD_POLICY, AST_POLICY], default=WORD_POLICY)
    parser.add_argument(
        "--question", default="What default word-window size and overlap are configured?"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        measured_code = implementation_hash(root)
        manifest = capture_repository(
            args.repo,
            revision=args.revision,
            repository_key=args.repository_key,
            include=args.include or ["ai/chunking.py"],
            policy=args.chunking_policy,
        )
        profile = PROFILES["nomic"]
        base_url = get_settings().ollama_base_url
        digest = _digest(base_url, profile.model)
        embedder = profile.build(base_url)
        engine = create_engine("sqlite://")
        metadata = MetaData()
        for table in Base.metadata.sorted_tables:
            copied = table.to_metadata(metadata)
            for column in copied.c:
                if isinstance(column.type, JSONB):
                    column.type = JSON()
        metadata.create_all(engine)
        try:
            with Session(engine, expire_on_commit=False) as session:
                workspace_id = uuid.uuid5(uuid.NAMESPACE_URL, "kt:snapshot-smoke:workspace")
                kb_id = uuid.uuid5(workspace_id, "kb")
                source_id = uuid.uuid5(kb_id, manifest.repository_key)
                workspace = Workspace(
                    id=workspace_id, name="isolated smoke", pinecone_namespace="snapshot_smoke"
                )
                kb = KnowledgeBase(id=kb_id, workspace_id=workspace_id, subject_person_name="smoke")
                source = Source(
                    id=source_id,
                    workspace_id=workspace_id,
                    knowledge_base_id=kb_id,
                    type="repository_snapshot",
                    status="manual",
                )
                session.add_all([workspace, kb, source])
                session.commit()
                store = InMemoryVectorStore()
                started = perf_counter()
                publication = publish_snapshot(
                    session,
                    workspace=workspace,
                    knowledge_base_id=kb_id,
                    source_id=source_id,
                    manifest=manifest,
                    embedder=embedder,
                    store=store,
                    embedding_profile=f"{profile.model}@{digest}:dim{profile.dimensions}:nomic-prefix-v1",
                )
                publication_ms = (perf_counter() - started) * 1000
                settings = Settings(
                    _env_file=None,
                    retrieval_mode="hybrid",
                    rerank_enabled=False,
                    search_context_enabled=False,
                    parent_expansion_enabled=False,
                    context_budget_enabled=False,
                )
                with (
                    patch("ai.rag.get_embedder", return_value=embedder),
                    patch("ai.rag.get_vector_store", return_value=store),
                    patch("ai.rag.get_settings", return_value=settings),
                ):
                    started = perf_counter()
                    retrieved = retrieve(
                        session,
                        workspace=workspace,
                        knowledge_base_id=kb_id,
                        query=args.question,
                        top_k=3,
                    )
                    retrieval_ms = (perf_counter() - started) * 1000
                if not retrieved or any(c.source is None for c in retrieved):
                    raise ValueError("live retrieval did not return verified repository evidence")
                started = perf_counter()
                resolved = verified_sources(
                    session,
                    workspace_id=workspace_id,
                    knowledge_base_id=kb_id,
                    chunk_ids=[c.chunk_id for c in retrieved],
                )
                lookup_ms = (perf_counter() - started) * 1000
                files = {f.path: f for f in manifest.files}
                for evidence in resolved.values():
                    ref = evidence.reference
                    original = files[ref.path]
                    if (
                        ref.commit != manifest.commit
                        or ref.blob != original.blob
                        or evidence.text != original.text[ref.start_char : ref.end_char]
                        or not evidence.is_current
                    ):
                        raise ValueError("resolved source differs from captured Git evidence")
                payload = {
                    "schema_version": 1,
                    "generated_at": datetime.now(UTC).isoformat(),
                    "snapshot_commit": manifest.commit,
                    "snapshot_tree": manifest.tree,
                    "manifest_sha256": manifest.digest,
                    "chunking_policy": manifest.policy,
                    "include": list(manifest.include),
                    "publication": asdict(publication),
                    "question": args.question,
                    "embed_model": profile.model,
                    "embed_digest": digest,
                    "embed_dim": profile.dimensions,
                    "document_prefix": profile.document_prefix,
                    "query_prefix": profile.query_prefix,
                    "embedding_truncate": False,
                    "publication_ms": publication_ms,
                    "retrieval_ms": retrieval_ms,
                    "source_lookup_ms": lookup_ms,
                    "evidence": [e.model_dump() for e in resolved.values()],
                    "storage": "isolated SQLite with JSON-compatible DDL + exact cosine vectors",
                    "live_retrieval_adapter_exercised": True,
                    "answer_generation_run": False,
                    "production_database_or_vectors_written": False,
                    "quality_or_load_benchmark": False,
                    "implementation_sha256": measured_code,
                    "implementation_starting_revision": _git_output(root, "rev-parse", "HEAD"),
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                }
        finally:
            engine.dispose()
        if digest != _digest(base_url, profile.model) or measured_code != implementation_hash(root):
            raise ValueError("embedding artifact or implementation changed during smoke validation")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"Snapshot smoke failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
