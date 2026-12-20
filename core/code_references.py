"""Scoped, revision-consistent one-hop import and candidate-name discovery."""

from __future__ import annotations

import uuid
from collections import defaultdict

from sqlalchemy.orm import Session

from ai.python_references import ReferencesCapacityError, module_name, syntax_references
from ai.reference_types import PythonReference, ReferenceSearchResult, ReferenceTarget
from ai.retrieval import RetrievalCapacityError
from ai.source_facts import MAX_SOURCE_BYTES, SourceFactsUnavailable
from ai.telemetry import count, traced
from ai.types import SourceExcerpt
from core.code_discovery import find_symbol
from core.provenance import ProvenanceError, verified_sources
from core.repository_snapshot import valid_path
from data.repositories import ChunkRepository


@traced("find_references")
def find_references(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    target: ReferenceTarget,
) -> ReferenceSearchResult:
    if not valid_path(target.path) or not target.path.endswith(".py"):
        raise ValueError("use an exact relative Python definition path")
    if target.module_root and not valid_path(target.module_root):
        raise ValueError("use a relative module-root directory without a trailing slash")
    target_module = module_name(target.path, target.module_root)
    if target_module is None:
        raise ValueError("target must map to an ASCII Python module below module_root")
    found = find_symbol(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        name=target.name,
        path=target.path,
        source_id=target.source_id,
    )
    result = ReferenceSearchResult(target=target, status="target_not_found")
    if len(found.matches) != 1:
        return result
    definition = found.matches[0]
    rows = ChunkRepository(session, workspace_id).reference_candidates(
        knowledge_base_id,
        target.source_id,
    )
    if len(rows) > 256:
        raise RetrievalCapacityError("reference chunk budget exceeded")
    documents = {d.id: d for _, d, _ in rows}
    if (
        len(documents) > 32
        or sum(len((d.text or "").encode("utf-8")) for d in documents.values()) > 524288
    ):
        raise RetrievalCapacityError("reference document/byte budget exceeded")
    if any(len((d.text or "").encode("utf-8")) > MAX_SOURCE_BYTES for d in documents.values()):
        raise RetrievalCapacityError("reference file byte budget exceeded")
    if not rows or any(s.commit_sha != definition.source.commit for _, _, s in rows):
        raise ProvenanceError("source changed while resolving reference target")
    sources = verified_sources(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        chunk_ids=[c.id for c, _, _ in rows],
    )
    if len(sources) != len(rows) or any(
        not s.is_current or s.reference.commit != definition.source.commit for s in sources.values()
    ):
        raise ProvenanceError("reference evidence changed during source validation")
    evidence: dict[uuid.UUID, list[SourceExcerpt]] = defaultdict(list)
    for chunk, document, _ in rows:
        evidence[document.id].append(sources[chunk.id])
    modules: dict[str, uuid.UUID] = {}
    for document in documents.values():
        module = module_name(document.repository_path or "", target.module_root)
        if module is not None:
            if module in modules:
                raise RetrievalCapacityError("ambiguous module paths; change source/module_root")
            modules[module] = document.id
    for document in documents.values():
        path, text = document.repository_path or "", document.text or ""
        module = module_name(path, target.module_root)
        if module is None:
            result.skipped_files.append(path)
            continue
        try:
            references = syntax_references(
                text,
                path=path,
                module=module,
                target_module=target_module,
                name=target.name,
            )
        except ReferencesCapacityError as exc:
            raise RetrievalCapacityError("reference parser/result budget exceeded") from exc
        except SourceFactsUnavailable:
            result.skipped_files.append(path)
            continue
        result.files_checked += 1
        for reference in references:
            backing = next(
                (
                    s
                    for s in evidence[document.id]
                    if s.reference.start_char
                    <= reference.start
                    < reference.end
                    <= s.reference.end_char
                ),
                None,
            )
            if backing is None:
                result.uncovered_spans += 1
                continue
            ref = backing.reference.model_copy(
                update={
                    "start_char": reference.start,
                    "end_char": reference.end,
                    "start_line": text.count("\n", 0, reference.start) + 1,
                    "end_line": text.count("\n", 0, reference.end - 1) + 1,
                    "symbol": None,
                }
            )
            result.matches.append(
                PythonReference(
                    kind=reference.kind,
                    association="import_syntax" if reference.kind == "import" else "candidate_only",
                    reason=reference.reason,
                    spelling=reference.spelling,
                    chunk_id=uuid.UUID(backing.chunk_id),
                    source=ref,
                )
            )
            if len(result.matches) > 64:
                raise RetrievalCapacityError("reference result budget exceeded")
    result.definition, result.status = definition, "ok"
    count("files_checked", result.files_checked)
    count("references", len(result.matches))
    if len(result.model_dump_json().encode("utf-8")) > 65536:
        raise RetrievalCapacityError("reference response byte budget exceeded")
    return result
