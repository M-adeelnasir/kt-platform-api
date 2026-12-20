"""Current indexed Python BM25 search with exact, bounded original-source excerpts."""

from __future__ import annotations

import re
import uuid

from sqlalchemy.orm import Session

from ai.code_search_types import CodeSearchHead, CodeSearchHit, CodeSearchRequest, CodeSearchResult
from ai.lexical import BM25Index, LexicalRecord, tokenize
from ai.retrieval import RetrievalCapacityError, retrieve_candidates
from ai.telemetry import count, traced
from core.provenance import ProvenanceError, verified_sources
from core.repository_snapshot import valid_path
from data.repositories import ChunkRepository


def bounded_excerpt(text: str, query: str) -> tuple[int, str]:
    terms = set(tokenize(query))
    anchor = next(
        (m.start() for m in re.finditer(r"\w+", text) if terms.intersection(tokenize(m.group()))), 0
    )
    start = max(0, anchor - 256)
    # Decode only a complete UTF-8 prefix, preserving original character coordinates.
    excerpt = text[start : start + 2048].encode("utf-8")[:4096].decode("utf-8", errors="ignore")
    return start, excerpt


@traced("search_code")
def search_code(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    knowledge_base_id: uuid.UUID,
    search: CodeSearchRequest,
) -> CodeSearchResult:
    for path in (search.path, search.path_prefix):
        if path is not None and not valid_path(path):
            raise ValueError("use a literal repository-relative path without a trailing slash")
    if search.path is not None and not search.path.lower().endswith(".py"):
        raise ValueError("code search currently supports Python paths")
    rows = ChunkRepository(session, workspace_id).code_search_candidates(
        knowledge_base_id,
        source_id=search.source_id,
        path=search.path,
        path_prefix=search.path_prefix,
    )
    if len(rows) > 256:
        raise RetrievalCapacityError("code search chunk budget exceeded; narrow the filters")
    documents = {d.id: d for _, d, _ in rows}
    if (
        len(documents) > 32
        or sum(len((d.text or "").encode("utf-8")) for d in documents.values()) > 524288
        or any(len((d.text or "").encode("utf-8")) > 200000 for d in documents.values())
    ):
        raise RetrievalCapacityError(
            "code search document/byte budget exceeded; narrow the filters"
        )
    heads = {
        s.source_id: CodeSearchHead(
            source_id=s.source_id, repository_key=s.repository_key, commit=s.commit_sha
        )
        for _, _, s in rows
    }
    if len(heads) > 8:
        raise RetrievalCapacityError("code search source budget exceeded; select one source")
    sources = verified_sources(
        session,
        workspace_id=workspace_id,
        knowledge_base_id=knowledge_base_id,
        chunk_ids=[c.id for c, _, _ in rows],
    )
    if len(sources) != len(rows) or any(
        not sources[c.id].is_current
        or sources[c.id].document_id != str(d.id)
        or sources[c.id].reference.commit != s.commit_sha
        or sources[c.id].reference.repository_key != s.repository_key
        for c, d, s in rows
    ):
        raise ProvenanceError("code search source view changed during validation")
    namespace = f"code-search:{workspace_id}:{knowledge_base_id}"
    index = BM25Index(
        namespace, [LexicalRecord(str(c.id), sources[c.id].text, {}) for c, _, _ in rows]
    )
    ranked = retrieve_candidates(
        search.query,
        embedder=None,
        store=None,
        namespace=namespace,
        top_k=max(1, len(rows)),
        mode="lexical",
        lexical_index=index,
    )
    metadata = {c.id: (d, s) for c, d, s in rows}
    matches = []
    for candidate in ranked[: search.top_k]:
        chunk_id = uuid.UUID(candidate.id)
        original = sources[chunk_id]
        document, snapshot = metadata[chunk_id]
        start, text = bounded_excerpt(original.text, search.query)
        offset = original.reference.start_char + start
        truncated = start != 0 or len(text) != len(original.text)
        ref = original.reference.model_copy(
            update={
                "start_char": offset,
                "end_char": offset + len(text),
                "start_line": original.reference.start_line + original.text.count("\n", 0, start),
                "end_line": original.reference.start_line
                + original.text.count("\n", 0, start + len(text) - 1),
                "symbol": None if truncated else original.reference.symbol,
            }
        )
        matches.append(
            CodeSearchHit(
                chunk_id=chunk_id,
                document_id=document.id,
                source_id=snapshot.source_id,
                score=candidate.score,
                text=text,
                source=ref,
                excerpt_truncated=truncated,
            )
        )
    result = CodeSearchResult(
        request=search,
        heads=list(heads.values()),
        candidate_chunks_checked=len(rows),
        ranked_matches=len(ranked),
        has_more=len(ranked) > len(matches),
        matches=matches,
    )
    if len(result.model_dump_json().encode("utf-8")) > 65536:
        raise RetrievalCapacityError("code search result byte budget exceeded")
    count("candidate_chunks", len(rows))
    count("ranked_matches", len(ranked))
    return result
