"""Build developer artifacts during snapshot publication, never during a search GET."""

from __future__ import annotations

import json
import uuid
from collections import Counter
from collections.abc import Sequence

from sqlalchemy.orm import Session

from ai.developer_index import DeveloperArtifact, IndexedCode
from ai.import_graph import import_edges
from ai.lexical import tokenize
from ai.source_facts import PythonSourceIndex, SourceFactsUnavailable
from ai.types import SourceFact, SourceReference
from core.repository_snapshot import SnapshotError, text_hash
from data.developer_indexes import DeveloperIndexRepository
from data.models import Chunk, DeveloperIndex, Document, RepositorySnapshot


def artifact_hash(payload: dict[str, object]) -> str:
    return text_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def build_developer_index(
    session: Session,
    snapshot: RepositorySnapshot,
    documents: Sequence[Document],
    chunks: Sequence[Chunk],
    *,
    chunking_policy: str,
) -> DeveloperArtifact:
    from ai.code_chunking import AST_POLICY, WORD_POLICY

    if chunking_policy not in {AST_POLICY, WORD_POLICY}:
        raise SnapshotError("unsupported developer index chunk policy")
    docs = {d.id: d for d in documents}
    indexes: dict[object, PythonSourceIndex | None] = {}
    unavailable = set()
    imports = []
    records = []
    for chunk in sorted(chunks, key=lambda c: str(c.id)):
        document = docs[chunk.document_id]
        path = document.repository_path or ""
        facts: tuple[SourceFact, ...] = ()
        if path.lower().endswith(".py"):
            if document.id not in indexes:
                try:
                    indexes[document.id] = PythonSourceIndex(document.text or "")
                    imports.extend(import_edges(path, document.text or ""))
                except SourceFactsUnavailable:
                    indexes[document.id] = None
                    unavailable.add(path)
            index = indexes[document.id]
            if index is not None:
                ref = SourceReference(
                    repository_key=snapshot.repository_key,
                    commit=snapshot.commit_sha,
                    blob=document.blob_sha or "",
                    path=path,
                    content_sha256=document.content_sha256 or "",
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    chunking_policy=AST_POLICY if chunking_policy == AST_POLICY else WORD_POLICY,
                )
                try:
                    facts = index.facts_for(str(chunk.id), ref, definitions_only=True)
                except SourceFactsUnavailable:
                    unavailable.add(path)
        terms = dict(Counter(tokenize(chunk.text)))
        records.append(
            IndexedCode(
                chunk_id=chunk.id,
                document_id=document.id,
                path=path,
                terms=terms,
                length=sum(terms.values()),
                facts=list(facts),
            )
        )
    if len(imports) > 4096:
        raise SnapshotError("developer import graph exceeds publication budget")
    artifact = DeveloperArtifact(
        snapshot_id=snapshot.id,
        workspace_id=snapshot.workspace_id,
        source_id=snapshot.source_id,
        repository_key=snapshot.repository_key,
        commit=snapshot.commit_sha,
        records=records,
        unavailable_python_files=sorted(unavailable),
        imports=imports,
    )
    payload = artifact.model_dump(mode="json")
    if len(artifact.model_dump_json().encode("utf-8")) > 33554432:
        raise SnapshotError("developer index exceeds 32 MiB publication budget")
    DeveloperIndexRepository(session, snapshot.workspace_id).store(
        DeveloperIndex(
            snapshot_id=snapshot.id,
            workspace_id=snapshot.workspace_id,
            payload_json=payload,
            payload_sha256=artifact_hash(payload),
        )
    )
    return artifact


def rebuild_current_index(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    kb_id: uuid.UUID,
    source_id: uuid.UUID,
) -> DeveloperArtifact:
    from ai.code_chunking import WORD_POLICY
    from core.provenance import verified_sources
    from data.snapshots import SnapshotRepository

    repo = SnapshotRepository(session, workspace_id)
    source = repo.source(kb_id, source_id, lock=True)
    if source is None or not source.sync_cursor:
        raise SnapshotError("current repository source not found")
    snapshot = repo.find(source_id, source.sync_cursor)
    if snapshot is None or snapshot.state != "ready":
        raise SnapshotError("current repository snapshot is not ready")
    documents, chunks = repo.documents(snapshot.id), repo.chunks(snapshot.id)
    if len(documents) > 1000 or len(chunks) > 4096:
        raise SnapshotError("developer rebuild exceeds snapshot budgets")
    verified = verified_sources(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=kb_id,
        chunk_ids=[c.id for c in chunks],
    )
    if len(verified) != len(chunks):
        raise SnapshotError("developer rebuild source view is incomplete")
    return build_developer_index(
        session,
        snapshot,
        documents,
        chunks,
        chunking_policy=(source.config_json or {}).get("chunking_policy", WORD_POLICY),
    )
