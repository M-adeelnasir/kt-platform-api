"""Scoped, revision-consistent one-hop import and candidate-name discovery."""

from __future__ import annotations

import uuid
from collections import defaultdict

from pydantic import ValidationError
from sqlalchemy.orm import Session

from ai.developer_index import DeveloperArtifact
from ai.import_graph import reexport_candidates
from ai.python_references import (
    importing_roots,
    mention_pattern,
    mentions,
    module_name,
    parse_python,
    syntax_references,
)
from ai.reference_types import (
    MAX_REFERENCE_FILES,
    MAX_REFERENCE_MATCHES,
    PythonReference,
    ReferenceSearchResult,
    ReferenceTarget,
)
from ai.retrieval import RetrievalCapacityError
from ai.source_facts import SourceFactsUnavailable
from ai.telemetry import count, traced
from ai.types import SourceExcerpt
from core.code_discovery import find_symbol
from core.developer_index import artifact_hash
from core.provenance import ProvenanceError, verified_sources
from core.repository_snapshot import text_hash, valid_path
from data.developer_indexes import DeveloperIndexRepository
from data.repositories import ChunkRepository

# Matches the snapshot publication ceiling; screening is a text scan, not a parse.
MAX_SCREENED_FILES = 1000
# Budgets for files that mention the target and therefore need verification and parsing.
MAX_CANDIDATE_CHUNKS = 2048
MAX_CANDIDATE_BYTES = 2_097_152
MAX_FILE_MATCHES = 1024
MAX_RESPONSE_BYTES = 65536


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
    repo = ChunkRepository(session, workspace_id)
    screened = repo.reference_documents(
        knowledge_base_id, target.source_id, limit=MAX_SCREENED_FILES + 1
    )
    if len(screened) > MAX_SCREENED_FILES:
        raise RetrievalCapacityError("reference source file budget exceeded")
    if not screened or any(commit != definition.source.commit for *_, commit in screened):
        raise ProvenanceError("source changed while resolving reference target")
    # Ruling a file out relies on its text, so altered text must fail rather than hide a match.
    if any(text_hash(text) != digest for _, _, text, digest, _ in screened):
        raise ProvenanceError("reference source text differs from its recorded digest")
    candidates: list[tuple[str, str, list[str]]] = [(target_module, target.name, [])]
    if target.follow_reexports:
        artifacts = DeveloperIndexRepository(session, workspace_id).active(
            knowledge_base_id, target.source_id
        )
        if len(artifacts) != 1:
            raise RetrievalCapacityError("persistent reference graph missing; rebuild source")
        stored = artifacts[0]
        if artifact_hash(stored.payload_json) != stored.payload_sha256:
            raise ProvenanceError("reference graph digest mismatch")
        try:
            artifact = DeveloperArtifact.model_validate(stored.payload_json)
        except ValidationError as exc:
            raise ProvenanceError("invalid persistent import graph") from exc
        if (
            artifact.commit != definition.source.commit
            or artifact.source_id != target.source_id
            or artifact.workspace_id != workspace_id
            or artifact.snapshot_id != stored.snapshot_id
            or artifact.repository_key != definition.source.repository_key
        ):
            raise ProvenanceError("reference graph is not at the target revision")
        try:
            candidates = reexport_candidates(
                artifact.imports,
                target_module=target_module,
                name=target.name,
                module_root=target.module_root,
                max_hops=target.max_hops,
            )
        except SourceFactsUnavailable as exc:
            raise RetrievalCapacityError("reference graph traversal budget exceeded") from exc
    named_modules = {module for module, _, _ in candidates}
    owners = [
        module
        for _, path, _, _, _ in screened
        if (module := module_name(path, target.module_root)) in named_modules
    ]
    if len(owners) != len(set(owners)):
        raise RetrievalCapacityError("ambiguous module paths; change source/module_root")

    patterns = [
        (mention_pattern(module, name, reexport=bool(chain)), (module, name, chain))
        for module, name, chain in candidates
    ]
    selected = [
        (document_id, path, text, relevant)
        for document_id, path, text, _, _ in screened
        if (relevant := [c for pattern, c in patterns if mentions(text, pattern)])
    ]
    result.files_ruled_out = len(screened) - len(selected)
    if (
        len(selected) > MAX_REFERENCE_FILES
        or sum(len(text.encode("utf-8")) for _, _, text, _ in selected) > MAX_CANDIDATE_BYTES
    ):
        raise RetrievalCapacityError("reference candidate file/byte budget exceeded")
    chunks = repo.reference_candidates(
        knowledge_base_id,
        target.source_id,
        [document_id for document_id, *_ in selected],
        limit=MAX_CANDIDATE_CHUNKS + 1,
    )
    if len(chunks) > MAX_CANDIDATE_CHUNKS:
        raise RetrievalCapacityError("reference candidate chunk budget exceeded")
    sources = verified_sources(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        chunk_ids=[c.id for c in chunks],
    )
    if len(sources) != len(chunks) or any(
        not s.is_current or s.reference.commit != definition.source.commit for s in sources.values()
    ):
        raise ProvenanceError("reference evidence changed during source validation")
    evidence: dict[uuid.UUID, list[SourceExcerpt]] = defaultdict(list)
    for chunk in chunks:
        evidence[chunk.document_id].append(sources[chunk.id])

    for document_id, path, text, relevant in selected:
        module = module_name(path, target.module_root)
        if module is None:
            result.skipped_files.append(path)
            continue
        try:
            parsed = parse_python(text)
            references_with_chains = [
                (r, chain)
                for candidate_module, name, chain in relevant
                for r in syntax_references(
                    parsed,
                    path=path,
                    module=module,
                    target_module=candidate_module,
                    name=name,
                    limit=MAX_FILE_MATCHES,
                )
            ]
        except SourceFactsUnavailable:
            # Unparseable, or over a per-file budget. One such file must not hide the others.
            result.skipped_files.append(path)
            continue
        result.files_checked += 1
        seen_spans = set()
        for reference, chain in references_with_chains:
            identity = (reference.start, reference.end, reference.kind)
            if identity in seen_spans:
                continue
            seen_spans.add(identity)
            backing = next(
                (
                    s
                    for s in evidence[document_id]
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
            result.matches_found += 1
            if len(result.matches) >= MAX_REFERENCE_MATCHES:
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
                    reason="reexport_associated_load"
                    if chain
                    and reference.kind == "load"
                    and reference.reason == "import_associated_load"
                    else reference.reason,
                    spelling=reference.spelling,
                    chunk_id=uuid.UUID(backing.chunk_id),
                    source=ref,
                    via_modules=chain,
                )
            )
    result.definition, result.status = definition, "ok"
    if not result.matches_found:
        result.suggested_module_roots = importing_roots(
            target.path, (text for _, _, text, _, _ in screened), current=target.module_root
        )[:8]
    count("files_checked", result.files_checked)
    count("files_ruled_out", result.files_ruled_out)
    count("references", result.matches_found)
    while len(result.model_dump_json().encode("utf-8")) > MAX_RESPONSE_BYTES:
        if not result.matches:
            raise RetrievalCapacityError("reference response byte budget exceeded")
        result.matches.pop()
    return result
