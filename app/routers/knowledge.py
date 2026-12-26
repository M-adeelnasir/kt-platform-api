"""Knowledge base endpoints: create/list KBs, ingest text, and ask grounded questions.

Ingest is enqueued to Celery (bursty/slow); ask is synchronous (retrieval + one LLM call).
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import uuid
from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status
from sqlalchemy.orm import Session

from ai.cancellation import RequestCancelled, cancellable
from ai.code_search_types import CodeSearchRequest, CodeSearchResult
from ai.developer_search_types import DeveloperSearchPage, DeveloperSearchRequest
from ai.llm import GenerationError
from ai.nli import VerificationError
from ai.rag import answer_question
from ai.reference_types import ReferenceSearchResult, ReferenceTarget
from ai.reranker import RerankingError
from ai.retrieval import RetrievalCapacityError
from ai.types import GroundedAnswer, SourceExcerpt, SymbolSearchResult
from app.deps import RequestContext, db_session, get_request_context
from app.schemas import (
    AskRequest,
    EmployeeOut,
    IngestTextRequest,
    JobEnqueuedResponse,
    KnowledgeBaseCreate,
    KnowledgeBaseDetailOut,
    KnowledgeBaseOut,
    KnowledgeItemOut,
    OnboardingViewOut,
    RepositoryOut,
    UnansweredQuestionOut,
)
from config import get_settings
from core.answer_history import AnswerHistoryPage, answer_history
from core.code_discovery import SYMBOL_PATTERN, find_symbol
from core.code_references import find_references
from core.code_search import search_code
from core.developer_search import DiscoveryCancelled, SearchCursorError, search_developer_index
from core.provenance import ProvenanceError, verified_sources
from data.developer_indexes import DeveloperIndexRepository
from data.repositories import (
    EmployeeRepository,
    KnowledgeBaseRepository,
    KnowledgeItemRepository,
    SourceRepository,
)
from data.snapshots import SnapshotRepository
from jobs.tasks import ingest_text_task, synthesize_task

router = APIRouter(prefix="/knowledge-bases", tags=["knowledge"])


@router.post("", response_model=KnowledgeBaseOut)
def create_knowledge_base(
    body: KnowledgeBaseCreate,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> KnowledgeBaseOut:
    kb = KnowledgeBaseRepository(session, ctx.workspace_id).create(body.subject_person_name)
    session.commit()
    return KnowledgeBaseOut.model_validate(kb)


@router.get("", response_model=list[KnowledgeBaseOut])
def list_knowledge_bases(
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> list[KnowledgeBaseOut]:
    kbs = KnowledgeBaseRepository(session, ctx.workspace_id).list()
    return [KnowledgeBaseOut.model_validate(kb) for kb in kbs]


def _require_kb(session: Session, ctx: RequestContext, kb_id: uuid.UUID) -> None:
    if KnowledgeBaseRepository(session, ctx.workspace_id).get(kb_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )


@router.get("/{kb_id}", response_model=KnowledgeBaseDetailOut)
def get_knowledge_base(
    kb_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> KnowledgeBaseDetailOut:
    kb = KnowledgeBaseRepository(session, ctx.workspace_id).get(kb_id)
    if kb is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Knowledge base not found"
        )
    employee = None
    if kb.employee_id is not None:
        emp = EmployeeRepository(session, ctx.workspace_id).get(kb.employee_id)
        employee = EmployeeOut.model_validate(emp) if emp else None
    return KnowledgeBaseDetailOut(
        id=kb.id,
        subject_person_name=kb.subject_person_name,
        status=kb.status,
        created_at=kb.created_at,
        employee=employee,
    )


@router.post("/{kb_id}/ingest", response_model=JobEnqueuedResponse)
def ingest_text(
    kb_id: uuid.UUID,
    body: IngestTextRequest,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> JobEnqueuedResponse:
    _require_kb(session, ctx, kb_id)
    source = SourceRepository(session, ctx.workspace_id).get_or_create(kb_id, type="upload")
    session.commit()
    async_result = ingest_text_task.delay(
        workspace_id=str(ctx.workspace_id),
        knowledge_base_id=str(kb_id),
        source_id=str(source.id),
        external_id=str(uuid.uuid4()),
        title=body.title,
        text=body.text,
        url=body.url,
    )
    return JobEnqueuedResponse(task_id=async_result.id)


async def _until_disconnected[T](
    request: Request, work: Callable[[], T], stopped: threading.Event
) -> T:
    """Run blocking work in a thread and signal it to stop once the client disconnects."""
    task = asyncio.create_task(asyncio.to_thread(work))
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.05)
            if not task.done() and await request.is_disconnected():
                stopped.set()
        return await task
    finally:
        # The thread still uses the request's database session, so wait for it before returning.
        stopped.set()
        if not task.done():
            with contextlib.suppress(DiscoveryCancelled, RequestCancelled):
                await asyncio.shield(task)


@router.post("/{kb_id}/ask", response_model=GroundedAnswer)
async def ask(
    kb_id: uuid.UUID,
    body: AskRequest,
    request: Request,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> GroundedAnswer:
    """Answer from this knowledge base. Closing the request stops generation and saves nothing."""
    _require_kb(session, ctx, kb_id)
    stopped = threading.Event()

    def answer() -> GroundedAnswer:
        with cancellable(stopped.is_set):
            return answer_question(
                session,
                workspace=ctx.workspace,
                knowledge_base_id=kb_id,
                question=body.question,
                follow_up_to=body.follow_up_to,
            )

    try:
        return await _until_disconnected(request, answer, stopped)
    except RequestCancelled as exc:
        raise HTTPException(status_code=499, detail="Question cancelled") from exc
    except LookupError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Earlier answer not found"
        ) from exc
    except GenerationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The answer model is temporarily unavailable.",
        ) from exc
    except (RetrievalCapacityError, RerankingError, ProvenanceError, VerificationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge search is temporarily unavailable.",
        ) from exc


@router.get("/{kb_id}/answers", response_model=AnswerHistoryPage)
def list_answer_history(
    kb_id: uuid.UUID,
    before: uuid.UUID | None = Query(default=None),
    limit: int = Query(default=20, ge=1, le=50),
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> AnswerHistoryPage:
    _require_kb(session, ctx, kb_id)
    try:
        return answer_history(
            session, workspace_id=ctx.workspace_id, kb_id=kb_id, before=before, limit=limit
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="Answer cursor not found") from exc


def _developer_search_request(
    query: str = Query(min_length=1, max_length=256),
    source_id: uuid.UUID | None = Query(default=None),
    path: str | None = Query(default=None, max_length=384),
    path_prefix: str | None = Query(default=None, max_length=384),
    top_k: int = Query(default=5, ge=1, le=10),
    kind: Literal["text", "symbol"] = Query(default="text"),
    language: Literal["python", "all"] = Query(default="python"),
    cursor: str | None = Query(default=None, max_length=1024),
) -> DeveloperSearchRequest:
    try:
        return DeveloperSearchRequest(
            query=query,
            source_id=source_id,
            path=path,
            path_prefix=path_prefix,
            top_k=top_k,
            kind=kind,
            language=language,
            cursor=cursor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid developer search request") from exc


@router.get("/{kb_id}/repositories", response_model=list[RepositoryOut])
def list_repositories(
    kb_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> list[RepositoryOut]:
    """Published repositories, and whether each one can be used in code search."""
    _require_kb(session, ctx, kb_id)
    snapshots = SnapshotRepository(session, ctx.workspace_id).active_snapshots(
        kb_id, limit=get_settings().repository_max_active_sources
    )
    indexed = {
        row.snapshot_id
        for row in DeveloperIndexRepository(session, ctx.workspace_id).active(kb_id, None)
    }
    return [
        RepositoryOut(
            source_id=s.source_id,
            repository_key=s.repository_key,
            commit=s.commit_sha,
            index_ready=s.id in indexed,
        )
        for s in snapshots
    ]


@router.get("/{kb_id}/developer-search", response_model=DeveloperSearchPage)
async def lookup_developer_index(
    kb_id: uuid.UUID,
    request: Request,
    search: DeveloperSearchRequest = Depends(_developer_search_request),
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> DeveloperSearchPage:
    _require_kb(session, ctx, kb_id)
    cancelled = threading.Event()

    def find() -> DeveloperSearchPage:
        return search_developer_index(
            session,
            workspace_id=ctx.workspace_id,
            knowledge_base_id=kb_id,
            search=search,
            cancelled=cancelled.is_set,
        )

    try:
        return await _until_disconnected(request, find, cancelled)
    except DiscoveryCancelled as exc:
        raise HTTPException(status_code=499, detail="Developer search cancelled") from exc
    except SearchCursorError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid developer search request") from exc
    except (RetrievalCapacityError, ProvenanceError) as exc:
        raise HTTPException(
            status_code=503, detail="Developer index unavailable; check or rebuild source"
        ) from exc


@router.get("/{kb_id}/code-search", response_model=CodeSearchResult)
def lookup_code(
    kb_id: uuid.UUID,
    query: str = Query(min_length=1, max_length=256),
    source_id: uuid.UUID | None = Query(default=None),
    path: str | None = Query(default=None, max_length=384),
    path_prefix: str | None = Query(default=None, max_length=384),
    top_k: int = Query(default=5, ge=1, le=10),
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> CodeSearchResult:
    _require_kb(session, ctx, kb_id)
    try:
        search = CodeSearchRequest(
            query=query, source_id=source_id, path=path, path_prefix=path_prefix, top_k=top_k
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail="Invalid code search query or filters."
        ) from exc
    try:
        return search_code(
            session, workspace_id=ctx.workspace_id, knowledge_base_id=kb_id, search=search
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RetrievalCapacityError, ProvenanceError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Code search unavailable; narrow filters or check source integrity.",
        ) from exc


@router.get("/{kb_id}/symbols", response_model=SymbolSearchResult)
def lookup_symbol(
    kb_id: uuid.UUID,
    name: str = Query(min_length=1, max_length=128, pattern=f"^(?:{SYMBOL_PATTERN})$"),
    path: str | None = Query(default=None, max_length=384),
    source_id: uuid.UUID | None = Query(default=None),
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> SymbolSearchResult:
    _require_kb(session, ctx, kb_id)
    try:
        return find_symbol(
            session,
            workspace_id=ctx.workspace_id,
            knowledge_base_id=kb_id,
            name=name,
            path=path,
            source_id=source_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RetrievalCapacityError, ProvenanceError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Symbol lookup unavailable; narrow the filters or check source integrity.",
        ) from exc


@router.get("/{kb_id}/references", response_model=ReferenceSearchResult)
def lookup_references(
    kb_id: uuid.UUID,
    name: str = Query(min_length=1, max_length=128, pattern=f"^(?:{SYMBOL_PATTERN})$"),
    path: str = Query(min_length=1, max_length=384),
    source_id: uuid.UUID = Query(),
    module_root: str = Query(default="", max_length=384),
    follow_reexports: bool = Query(default=False),
    max_hops: int = Query(default=3, ge=1, le=4),
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> ReferenceSearchResult:
    _require_kb(session, ctx, kb_id)
    try:
        return find_references(
            session,
            workspace_id=ctx.workspace_id,
            knowledge_base_id=kb_id,
            target=ReferenceTarget(
                name=name,
                path=path,
                source_id=source_id,
                module_root=module_root,
                follow_reexports=follow_reexports,
                max_hops=max_hops,
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (RetrievalCapacityError, ProvenanceError) as exc:
        raise HTTPException(
            status_code=503,
            detail="Reference lookup unavailable; check scope, integrity, or resource limits.",
        ) from exc


@router.get("/{kb_id}/sources/chunks/{chunk_id}", response_model=SourceExcerpt)
def get_source_chunk(
    kb_id: uuid.UUID,
    chunk_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> SourceExcerpt:
    _require_kb(session, ctx, kb_id)
    try:
        sources = verified_sources(
            session,
            workspace_id=ctx.workspace_id,
            knowledge_base_id=kb_id,
            chunk_ids=[chunk_id],
            current_only=False,
        )
    except ProvenanceError as exc:
        raise HTTPException(
            status_code=409, detail="Stored source failed integrity checks."
        ) from exc
    if chunk_id not in sources:
        raise HTTPException(status_code=404, detail="Source evidence not found")
    return sources[chunk_id]


@router.post("/{kb_id}/synthesize", response_model=JobEnqueuedResponse)
def synthesize(
    kb_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> JobEnqueuedResponse:
    """Regenerate the KB's knowledge artifacts (overview/gotchas/glossary + gaps), in background."""
    _require_kb(session, ctx, kb_id)
    async_result = synthesize_task.delay(str(ctx.workspace_id), str(kb_id))
    return JobEnqueuedResponse(task_id=async_result.id)


@router.get("/{kb_id}/export")
def export_knowledge_base(
    kb_id: uuid.UUID,
    format: str = Query("md", pattern="^(md|html)$"),
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> Response:
    """Download a knowledge-transfer report for the KB (Markdown or print-ready HTML)."""
    from core.export import build_html, build_markdown

    try:
        if format == "html":
            slug, content = build_html(session, ctx.workspace_id, kb_id)
            # inline so the styled report renders in the browser (Print → Save as PDF).
            media, ext, disposition = "text/html; charset=utf-8", "html", "inline"
        else:
            slug, content = build_markdown(session, ctx.workspace_id, kb_id)
            media, ext, disposition = "text/markdown; charset=utf-8", "md", "attachment"
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media,
        headers={"Content-Disposition": f'{disposition}; filename="continuity-{slug}.{ext}"'},
    )


@router.get("/{kb_id}/onboarding", response_model=OnboardingViewOut)
def get_onboarding(
    kb_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> OnboardingViewOut:
    """Guided successor reading path over the KB's synthesized knowledge (plan §13.16).

    Returns `ready=False` with no steps when nothing has been synthesized yet.
    """
    from core.onboarding import build_onboarding

    try:
        view = build_onboarding(session, ctx.workspace_id, kb_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return OnboardingViewOut.model_validate(view, from_attributes=True)


@router.get("/{kb_id}/unanswered", response_model=list[UnansweredQuestionOut])
def list_unanswered(
    kb_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> list[UnansweredQuestionOut]:
    """Questions the oracle abstained on for this KB — the gaps worth capturing next."""
    _require_kb(session, ctx, kb_id)
    from core.insights import unanswered_questions

    items = unanswered_questions(session, ctx.workspace_id, kb_id)
    return [UnansweredQuestionOut.model_validate(i, from_attributes=True) for i in items]


@router.get("/{kb_id}/knowledge-items", response_model=list[KnowledgeItemOut])
def list_knowledge_items(
    kb_id: uuid.UUID,
    ctx: RequestContext = Depends(get_request_context),
    session: Session = Depends(db_session),
) -> list[KnowledgeItemOut]:
    _require_kb(session, ctx, kb_id)
    items = KnowledgeItemRepository(session, ctx.workspace_id).list_for_kb(kb_id)
    return [KnowledgeItemOut.model_validate(i) for i in items]
