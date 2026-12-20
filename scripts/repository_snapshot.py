"""Capture committed allowlisted source; optionally publish using a dedicated DB session.

uv run python -m scripts.repository_snapshot --repo . --repository-key kt --include ai
Add --publish --workspace-id ... --kb-id ... to create a manual source, then reuse
its returned --source-id on updates. Capture alone never uses DB/model services.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from ai.code_chunking import AST_POLICY, WORD_POLICY
from ai.embedder import Embedder
from ai.embedding_cache import EmbeddingIdentity
from core.repository_snapshot import SnapshotError, capture_repository


class PinnedEmbedder:
    def __init__(self, provider: Embedder, identity: Callable[[], str], expected: str) -> None:
        self.provider, self.identity, self.expected = provider, identity, expected

    @property
    def dim(self) -> int:
        return self.provider.dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.provider.embed_documents(texts)
        if self.identity() != self.expected:
            raise SnapshotError("embedding artifact changed before publication")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError("the snapshot importer only embeds documents")

    def document_identity(self) -> EmbeddingIdentity:
        from ai.providers import DocumentIdentityProvider

        if not isinstance(self.provider, DocumentIdentityProvider):
            raise SnapshotError("embedding provider does not expose a cache identity")
        identity = self.provider.document_identity()
        if identity.artifact_digest != self.expected or self.identity() != self.expected:
            raise SnapshotError("embedding artifact changed before publication")
        return identity


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--repository-key", required=True)
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--include", action="append", required=True)
    parser.add_argument("--chunking-policy", choices=[WORD_POLICY, AST_POLICY], default=WORD_POLICY)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--workspace-id", type=uuid.UUID)
    parser.add_argument("--kb-id", type=uuid.UUID)
    parser.add_argument("--source-id", type=uuid.UUID)
    parser.add_argument("--restore", action="store_true")
    parser.add_argument("--rebase-staged", action="store_true")
    parser.add_argument("--allow-empty", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.publish and (not args.workspace_id or not args.kb_id):
            raise SnapshotError("publication requires workspace-id and kb-id")
        manifest = capture_repository(
            args.repo,
            revision=args.revision,
            repository_key=args.repository_key,
            include=args.include,
            policy=args.chunking_policy,
        )
        output = (
            args.output
            or Path(".repository_snapshots") / f"{manifest.repository_key}-{manifest.commit}.json"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        summary: dict[str, object] = {
            "commit": manifest.commit,
            "tree": manifest.tree,
            "files": len(manifest.files),
            "manifest_sha256": manifest.digest,
            "chunking_policy": manifest.policy,
            "manifest_path": str(output),
            "excluded_paths": list(manifest.excluded_paths),
            "published": False,
        }
        if args.publish:
            from ollama import Client

            from ai.providers import get_embedder
            from config import get_settings
            from core.repository_ingest import publish_snapshot
            from data.db import SessionLocal
            from data.repositories import (
                KnowledgeBaseRepository,
                SourceRepository,
                WorkspaceRepository,
            )
            from vector import get_vector_store

            settings = get_settings()
            client = Client(host=settings.ollama_base_url, timeout=10)

            def identity() -> str:
                for model in client.list().models:
                    if model.model == settings.embed_model and model.digest:
                        return model.digest
                raise SnapshotError("configured embedding artifact is not installed")

            digest = identity()
            embedder = PinnedEmbedder(get_embedder(), identity, digest)
            profile = f"{settings.embed_model}@{digest}:dim{embedder.dim}:nomic-prefix-v1"
            with SessionLocal() as session:
                workspace = WorkspaceRepository(session).get(args.workspace_id)
                kb = KnowledgeBaseRepository(session, args.workspace_id).get(args.kb_id)
                if workspace is None or kb is None:
                    raise SnapshotError("workspace/knowledge base not found")
                source_id = args.source_id
                if source_id is None:
                    source = SourceRepository(session, workspace.id).create(
                        kb.id,
                        "repository_snapshot",
                        {"repository_key": manifest.repository_key},
                    )
                    source.status = "manual"
                    session.commit()
                    source_id = source.id
                    print(f"Created manual repository source {source_id}", file=sys.stderr)
                result = publish_snapshot(
                    session,
                    workspace=workspace,
                    knowledge_base_id=kb.id,
                    source_id=source_id,
                    manifest=manifest,
                    embedder=embedder,
                    store=get_vector_store(),
                    embedding_profile=profile,
                    restore=args.restore,
                    rebase_staged=args.rebase_staged,
                    allow_empty=args.allow_empty,
                )
                summary.update({**asdict(result), "published": True})
        print(json.dumps(summary, indent=2, default=str))
        return 0
    except Exception as exc:
        # CLI-only boundary; avoid dumping credentials or source bodies in tracebacks.
        detail = (
            str(exc) if isinstance(exc, SnapshotError) else "check service/configuration and retry"
        )
        print(f"Snapshot operation failed: {type(exc).__name__}: {detail}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
