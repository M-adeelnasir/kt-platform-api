"""Read-only paged search over persistent snapshot tokens and exact Python definitions."""

from __future__ import annotations

import base64
import json
import uuid
from collections.abc import Callable

from pydantic import ValidationError
from sqlalchemy.orm import Session

from ai.code_search_types import CodeSearchHead
from ai.developer_index import DeveloperArtifact, bm25_scores
from ai.developer_search_types import (
    DeveloperSearchHit,
    DeveloperSearchPage,
    DeveloperSearchRequest,
)
from ai.retrieval import RetrievalCapacityError
from core.code_search import bounded_excerpt
from core.developer_index import artifact_hash
from core.provenance import ProvenanceError, verified_sources
from core.repository_snapshot import valid_path
from data.developer_indexes import DeveloperIndexRepository
from data.repositories import KnowledgeBaseRepository, StaleKnowledgeError
from data.snapshots import SnapshotRepository


class DiscoveryCancelled(RuntimeError):
    pass


class SearchCursorError(ValueError):
    pass


def search_developer_index(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    search: DeveloperSearchRequest,
    cancelled: Callable[[], bool] | None = None,
) -> DeveloperSearchPage:
    def checkpoint() -> None:
        if cancelled is not None and cancelled():
            raise DiscoveryCancelled("developer search cancelled")

    checkpoint()
    for path in (search.path, search.path_prefix):
        if path is not None and not valid_path(path):
            raise ValueError("use a literal repository-relative path")
    kb_repo = KnowledgeBaseRepository(session, workspace_id)
    kb = kb_repo.get(knowledge_base_id)
    if kb is None:
        raise LookupError("knowledge base not found")
    revision = kb.content_revision
    snapshots = SnapshotRepository(session, workspace_id).active_snapshots(
        knowledge_base_id, limit=9, source_id=search.source_id
    )
    if len(snapshots) > 8:
        raise RetrievalCapacityError("developer search source budget exceeded")
    rows = DeveloperIndexRepository(session, workspace_id).active(
        knowledge_base_id, search.source_id
    )
    if {r.snapshot_id for r in rows} != {s.id for s in snapshots}:
        raise RetrievalCapacityError("active developer index missing; rebuild the selected source")
    snapshot_map = {s.id: s for s in snapshots}
    artifacts = []
    for row in rows:
        checkpoint()
        if artifact_hash(row.payload_json) != row.payload_sha256:
            raise ProvenanceError("developer artifact digest mismatch")
        try:
            artifact = DeveloperArtifact.model_validate(row.payload_json)
        except ValidationError as exc:
            raise ProvenanceError("invalid developer artifact") from exc
        snapshot = snapshot_map[row.snapshot_id]
        if (
            artifact.snapshot_id != snapshot.id
            or artifact.workspace_id != workspace_id
            or artifact.source_id != snapshot.source_id
            or artifact.commit != snapshot.commit_sha
            or artifact.repository_key != snapshot.repository_key
        ):
            raise ProvenanceError("developer artifact differs from active snapshot")
        artifacts.append(artifact)
    records = [
        r
        for a in artifacts
        for r in a.records
        if (
            (search.language == "all" or r.path.lower().endswith(".py"))
            and (search.path is None or r.path == search.path)
            and (search.path_prefix is None or r.path.startswith(search.path_prefix + "/"))
        )
    ]
    if len(records) > 8192 or len({r.chunk_id for r in records}) != len(records):
        raise RetrievalCapacityError("developer search record capacity/identity exceeded")
    checkpoint()
    if search.kind == "symbol":
        ranked = sorted(
            [(r, 1.0) for r in records if any(f.symbol == search.query for f in r.facts)],
            key=lambda pair: str(pair[0].chunk_id),
        )
    else:
        ranked = bm25_scores(records, search.query)
    fence = artifact_hash(
        {
            "workspace_id": str(workspace_id),
            "kb_id": str(knowledge_base_id),
            "revision": revision,
            "request": search.model_dump(mode="json", exclude={"cursor"}),
            "artifacts": [(str(r.snapshot_id), r.payload_sha256) for r in rows],
        }
    )
    offset = 0
    if search.cursor is not None:
        try:
            decoded = json.loads(base64.b64decode(search.cursor, altchars=b"-_", validate=True))
            if set(decoded) != {"fence", "offset"} or decoded["fence"] != fence:
                raise ValueError
            offset = decoded["offset"]
            if type(offset) is not int or not 0 < offset < len(ranked):
                raise ValueError
        except (ValueError, TypeError, KeyError) as exc:
            raise SearchCursorError(
                "cursor is invalid or its query/source revision changed"
            ) from exc
    selected = ranked[offset : offset + search.top_k]
    sources = verified_sources(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        chunk_ids=[r.chunk_id for r, _ in selected],
    )
    artifact_by_chunk = {r.chunk_id: a for a in artifacts for r in a.records}
    matches = []
    for record, score in selected:
        checkpoint()
        source = sources.get(record.chunk_id)
        artifact = artifact_by_chunk[record.chunk_id]
        if (
            source is None
            or not source.is_current
            or source.document_id != str(record.document_id)
            or source.reference.commit != artifact.commit
            or source.reference.path != record.path
            or source.reference.repository_key != artifact.repository_key
        ):
            raise ProvenanceError("developer search evidence changed")
        start, excerpt = bounded_excerpt(source.text, search.query)
        original = source.reference
        truncated = start != 0 or len(excerpt) != len(source.text)
        reference = original.model_copy(
            update={
                "start_char": original.start_char + start,
                "end_char": original.start_char + start + len(excerpt),
                "start_line": original.start_line + source.text.count("\n", 0, start),
                "end_line": original.start_line
                + source.text.count("\n", 0, start + len(excerpt) - 1),
                "symbol": None if truncated else original.symbol,
            }
        )
        matches.append(
            DeveloperSearchHit(
                chunk_id=record.chunk_id,
                document_id=record.document_id,
                source_id=artifact.source_id,
                score=score,
                text=excerpt,
                source=reference,
                excerpt_truncated=truncated,
                definitions=[f for f in record.facts if f.symbol == search.query]
                if search.kind == "symbol"
                else [],
            )
        )
    next_offset = offset + len(selected)
    cursor = (
        base64.urlsafe_b64encode(
            json.dumps({"fence": fence, "offset": next_offset}, separators=(",", ":")).encode()
        ).decode()
        if next_offset < len(ranked)
        else None
    )
    try:
        kb_repo.require_revision(knowledge_base_id, revision)
    except StaleKnowledgeError as exc:
        raise ProvenanceError("source changed during developer search") from exc
    result = DeveloperSearchPage(
        request=search,
        heads=[
            CodeSearchHead(source_id=a.source_id, repository_key=a.repository_key, commit=a.commit)
            for a in artifacts
        ],
        content_revision=revision,
        candidate_chunks_checked=len(records),
        ranked_matches=len(ranked),
        offset=offset,
        next_cursor=cursor,
        matches=matches,
        unavailable_python_files=sorted({p for a in artifacts for p in a.unavailable_python_files}),
    )
    if len(result.model_dump_json().encode("utf-8")) > 131072:
        raise RetrievalCapacityError("developer response budget exceeded")
    checkpoint()
    return result
