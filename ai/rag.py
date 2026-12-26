"""RAG retrieval + the grounded-answer contract (plan §7).

The oracle answers ONLY from retrieved context, cites the chunks it used, and abstains when
the context is insufficient — never from the base model's own knowledge (plan §2, §3). On the
small local model this discipline is enforced with a strict prompt + JSON output and validated
downstream; the eval harness (later) measures how well it holds.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.orm import Session

from ai.cancellation import checkpoint
from ai.context import (
    SearchDocument,
    context_block,
    plan_context,
    search_texts,
)
from ai.conversation import MAX_EARLIER_QUESTIONS, joined_question
from ai.lexical import BM25Index, LexicalRecord
from ai.lexical_cache import LexicalIndexKey
from ai.llm import generate_contract
from ai.providers import get_embedder, get_lexical_cache, get_llm, get_nli, get_reranker
from ai.reranker import RerankingError, rerank_candidates
from ai.retrieval import RetrievalCapacityError, RetrievalMode, retrieve_candidates
from ai.source_facts import MAX_CATALOGUE_BYTES, MAX_FACTS
from ai.telemetry import count, stage, traced
from ai.token_budget import ANSWER_TOKENS, estimate_tokens, fitting
from ai.types import (
    AbstentionReason,
    Citation,
    GroundedAnswer,
    LLMMessage,
    SourceFact,
    SourceReference,
)
from ai.verification import (
    CLAIM_PROMPT,
    SOURCE_FACT_PROMPT,
    ClaimsPayload,
    VerificationPolicy,
    verify_claims,
)
from config import get_settings
from core.provenance import ProvenanceError, verified_sources
from core.source_facts import source_fact_catalogues
from core.source_structure import SourceStructure
from data.models import Chunk, Workspace
from data.repositories import (
    ChunkRepository,
    DocumentRepository,
    KnowledgeBaseRepository,
    QaQueryRepository,
    SourceRepository,
    StaleKnowledgeError,
)
from data.snapshots import SnapshotRepository
from vector import get_vector_store
from vector.snapshots import SnapshotSearchView

logger = logging.getLogger(__name__)

TOP_K = 8

_GROUNDING_PROMPT = (
    "You are a knowledge-transfer assistant. Answer the user's question USING ONLY the "
    "numbered context passages provided. Do not use any outside or prior knowledge.\n"
    "- If the context does not contain enough information to answer, you MUST abstain.\n"
    "- Cite the passages you used by their numbers.\n"
    "- Attribute authorship, ownership, and contributions only when a passage explicitly "
    "supports the attribution. Access to an account is not proof of authorship or ownership.\n"
)

_LEGACY_OUTPUT_PROMPT = (
    "Respond with a JSON object of exactly this shape:\n"
    '{"answer": string, "citations": number[], "abstained": boolean}\n'
    'When abstaining, set "abstained" true, "citations" to [], and let "answer" briefly say '
    "the knowledge base does not cover this."
)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    text: str
    score: float
    title: str | None
    url: str | None
    parent_id: str | None = None
    retrieval_role: str = "matched"
    source: SourceReference | None = None
    source_facts: tuple[SourceFact, ...] = ()


def _lexical_index(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    structure: SourceStructure,
) -> BM25Index | None:
    """The scoped BM25 index for current evidence, or None when the corpus is over budget."""
    settings = get_settings()
    chunk_repo = ChunkRepository(session, workspace.id)
    kb = KnowledgeBaseRepository(session, workspace.id).get(knowledge_base_id)
    with stage("lexical_scope"):
        chunk_count = chunk_repo.count_for_kb(
            knowledge_base_id, limit=settings.lexical_max_chunks + 1
        )
    if chunk_count > settings.lexical_max_chunks:
        count("lexical_over_budget", 1)
        logger.warning("lexical chunk budget exceeded for KB %s", knowledge_base_id)
        return None

    def build() -> BM25Index:
        with stage("lexical_build"):
            corpus = chunk_repo.list_for_kb(knowledge_base_id, limit=settings.lexical_max_chunks)
            texts = {str(c.id): c.text for c in corpus}
            if settings.search_context_enabled:
                texts = _header_texts(
                    session, workspace, knowledge_base_id, corpus, structure=structure
                )
            scope = {
                "workspace_id": str(workspace.id),
                "knowledge_base_id": str(knowledge_base_id),
            }
            return BM25Index(
                workspace.pinecone_namespace,
                [LexicalRecord(cid, text, scope) for cid, text in texts.items()],
            )

    if kb is None or not chunk_count:
        return build()
    index, cached = get_lexical_cache().get(
        LexicalIndexKey(
            workspace.id,
            knowledge_base_id,
            kb.content_revision,
            chunk_count,
            settings.search_context_enabled,
        ),
        build,
    )
    count("lexical_index_cached", int(cached))
    return index


def _header_texts(
    session: Session,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    corpus: Sequence[Chunk],
    *,
    structure: SourceStructure,
) -> dict[str, str]:
    settings = get_settings()
    document_ids = list({c.document_id for c in corpus})
    if len(document_ids) > settings.search_context_max_documents:
        raise RetrievalCapacityError("search-header document budget exceeded")
    documents = DocumentRepository(session, workspace.id).search_documents(
        knowledge_base_id,
        document_ids,
        max_markdown_characters=settings.search_context_max_markdown_characters,
    )
    if any(
        d.markdown is not None and len(d.markdown) > settings.search_context_max_markdown_characters
        for d in documents.values()
    ):
        raise RetrievalCapacityError("search-header Markdown budget exceeded")
    return search_texts(
        [structure.evidence(c) for c in corpus],
        {str(cid): SearchDocument(str(cid), d.title, d.markdown) for cid, d in documents.items()},
    )


@traced("rag_retrieve")
def retrieve(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    query: str,
    top_k: int = TOP_K,
    mode: RetrievalMode | None = None,
) -> list[RetrievedChunk]:
    settings = get_settings()
    retrieval_mode = settings.retrieval_mode if mode is None else mode
    if settings.search_context_enabled and retrieval_mode == "dense":
        raise RetrievalCapacityError("search headers require a lexical retrieval branch")
    selection_k = settings.rerank_candidate_k if settings.rerank_enabled else top_k
    if settings.rerank_enabled and selection_k < top_k:
        raise RerankingError("reranker candidate budget is smaller than final cutoff")
    chunk_repo = ChunkRepository(session, workspace.id)
    doc_repo = DocumentRepository(session, workspace.id)
    structure = SourceStructure(doc_repo, SourceRepository(session, workspace.id))
    lexical_index = None
    if retrieval_mode != "dense":
        lexical_index = _lexical_index(
            session, workspace=workspace, knowledge_base_id=knowledge_base_id, structure=structure
        )
        if lexical_index is None:
            if retrieval_mode == "lexical" or settings.lexical_overflow == "fail":
                raise RetrievalCapacityError(
                    "scoped lexical corpus exceeds configured chunk budget"
                )
            retrieval_mode = "dense"
    vector_store = None
    if retrieval_mode != "lexical":
        active = SnapshotRepository(session, workspace.id).active_snapshots(
            knowledge_base_id,
            limit=settings.repository_max_active_sources + 1,
        )
        if len(active) > settings.repository_max_active_sources:
            raise RetrievalCapacityError("active repository source search budget exceeded")
        if len({s.embedding_profile for s in active}) > 1:
            raise RetrievalCapacityError("active repository embedding profiles differ")
        raw_store = get_vector_store()
        vector_store = (
            SnapshotSearchView(raw_store, workspace.pinecone_namespace, [s.id for s in active])
            if active
            else raw_store
        )
    matches = retrieve_candidates(
        query,
        embedder=get_embedder() if retrieval_mode != "lexical" else None,
        store=vector_store,
        namespace=workspace.pinecone_namespace,
        top_k=selection_k,
        metadata_filter={"knowledge_base_id": str(knowledge_base_id)},
        mode=retrieval_mode,
        lexical_index=lexical_index,
        candidate_k=settings.retrieval_candidate_k,
        rank_constant=settings.retrieval_rrf_constant,
    )
    if not matches:
        return []

    chunk_ids = [uuid.UUID(m.id) for m in matches]
    with stage("candidate_hydration"):
        chunks = chunk_repo.get_many(chunk_ids, knowledge_base_id=knowledge_base_id)
    if settings.rerank_enabled:
        if not chunks:
            return []
        with stage("reranking"):
            matches = rerank_candidates(
                query,
                matches,
                {str(cid): chunk.text for cid, chunk in chunks.items()},
                get_reranker(),
                top_k=top_k,
            )
    doc_cache: dict[uuid.UUID, tuple[str | None, str | None]] = {}
    snapshot_documents: set[uuid.UUID] = set()

    if settings.parent_expansion_enabled:
        anchors = [chunks[uuid.UUID(m.id)] for m in matches if uuid.UUID(m.id) in chunks]
        positions = structure.positions(
            anchors, max_parent_children=settings.context_max_parent_children
        )
        chunks = {c.id: c for c in chunk_repo.get_by_positions(knowledge_base_id, positions)}

    retrieved: list[RetrievedChunk] = []
    for m in matches:
        chunk = chunks.get(uuid.UUID(m.id))
        if chunk is None:
            continue  # vector exists but row was deleted — skip
        if chunk.document_id not in doc_cache:
            doc = doc_repo.get(chunk.document_id)
            if doc and getattr(doc, "snapshot_id", None) is not None:
                snapshot_documents.add(chunk.document_id)
            doc_cache[chunk.document_id] = (doc.title if doc else None, doc.url if doc else None)
        title, url = doc_cache[chunk.document_id]
        retrieved.append(
            RetrievedChunk(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                text=chunk.text,
                score=m.score,
                title=title,
                url=url,
            )
        )
    if settings.context_budget_enabled or settings.parent_expansion_enabled:
        evidence = {}
        for chunk in chunks.values():
            if chunk.document_id not in doc_cache:
                doc = doc_repo.get(chunk.document_id)
                if doc and getattr(doc, "snapshot_id", None) is not None:
                    snapshot_documents.add(chunk.document_id)
                doc_cache[chunk.document_id] = (
                    doc.title if doc else None,
                    doc.url if doc else None,
                )
            evidence[str(chunk.id)] = structure.evidence(chunk, doc_cache[chunk.document_id][0])
        plan = plan_context(
            [evidence[str(c.chunk_id)] for c in retrieved],
            list(evidence.values()),
            expand=settings.parent_expansion_enabled,
            max_bytes=settings.context_max_bytes,
            max_chunks=settings.context_max_chunks,
        )
        scores = {str(c.chunk_id): c.score for c in retrieved}
        retrieved = [
            RetrievedChunk(
                chunk_id=uuid.UUID(c.id),
                document_id=uuid.UUID(c.document_id),
                text=c.text,
                score=scores.get(c.id, 0.0),
                title=c.title,
                url=doc_cache[uuid.UUID(c.document_id)][1],
                parent_id=plan.parent_ids[c.id],
                retrieval_role=plan.roles[c.id],
            )
            for c in plan.chunks
        ]
        logger.info(
            "context: %d bytes, %d children, %d skipped",
            plan.rendered_bytes,
            len(plan.chunks),
            len(plan.skipped),
        )
    if snapshot_documents:
        refs = verified_sources(
            session,
            workspace_id=workspace.id,
            knowledge_base_id=knowledge_base_id,
            chunk_ids=[c.chunk_id for c in retrieved if c.document_id in snapshot_documents],
        )
        catalogues = (
            source_fact_catalogues(
                session,
                workspace_id=workspace.id,
                knowledge_base_id=knowledge_base_id,
                sources=refs,
            )
            if settings.verification_enabled
            else {}
        )
        retrieved = [
            replace(
                c,
                source=refs[c.chunk_id].reference,
                source_facts=catalogues.get(c.chunk_id, ()),
                url=f"/knowledge-bases/{knowledge_base_id}/sources/chunks/{c.chunk_id}",
            )
            if c.document_id in snapshot_documents
            else c
            for c in retrieved
            if c.document_id not in snapshot_documents or c.chunk_id in refs
        ]
    return retrieved


@dataclass(frozen=True)
class ContextChunk:
    """A retrieved chunk ready to feed the grounding prompt (DB-independent — string ids)."""

    chunk_id: str
    document_id: str
    text: str
    title: str | None = None
    url: str | None = None
    source: SourceReference | None = None
    source_facts: tuple[SourceFact, ...] = ()


def _build_context(chunks: list[ContextChunk], *, source_facts: bool = False) -> str:
    context = "\n\n".join(
        context_block(i, c.document_id, c.text, c.title) for i, c in enumerate(chunks, 1)
    )
    if source_facts:
        facts = [
            {"claim": {"kind": "source_fact", "fact_id": f.id, "citations": [i]}, "text": f.text}
            for i, chunk in enumerate(chunks, 1)
            for f in chunk.source_facts
        ]
        catalogue = json.dumps(facts, ensure_ascii=False)
        if len(facts) > MAX_FACTS or len(catalogue.encode("utf-8")) > MAX_CATALOGUE_BYTES:
            raise RetrievalCapacityError("source fact prompt catalogue budget exceeded")
        if facts:
            context += "\n\nServer source-fact catalogue (syntax only):\n" + catalogue
    return context


def _system_prompt(
    subject: str | None, *, verification: bool = False, source_facts: bool = False
) -> str:
    contract = SOURCE_FACT_PROMPT if source_facts else CLAIM_PROMPT
    prompt = _GROUNDING_PROMPT + (contract if verification else _LEGACY_OUTPUT_PROMPT)
    if subject:
        prompt += (
            f"\n\nThis knowledge base concerns {subject}. Sources collected from their "
            "connected accounts may include work by other people. If the passages do not "
            "establish who authored, owns, or contributed to something, abstain from that "
            "attribution."
        )
    return prompt


def _user_prompt(question: str, rendered: str, earlier_questions: Sequence[str]) -> str:
    earlier = ""
    if earlier_questions:
        listed = "\n".join(f"- {q}" for q in earlier_questions)
        earlier = (
            "Earlier questions, oldest first. Use them only to understand what the question "
            f"refers to:\n{listed}\n\n"
        )
    return f"Context passages:\n\n{rendered}\n\n{earlier}Question: {question}"


def _fit_window(
    context: list[ContextChunk], prompt: str, *, num_ctx: int, source_facts: bool
) -> list[ContextChunk]:
    """Leave out the lowest-ranked passages that would push the prompt past the window."""
    budget = num_ctx - ANSWER_TOKENS - estimate_tokens(prompt)
    costs = [estimate_tokens(_build_context([c], source_facts=source_facts)) for c in context]
    kept = [context[i] for i in fitting(costs, budget)]
    count("context_passages_dropped", len(context) - len(kept))
    if len(kept) < len(context):
        logger.info("model window: kept %d of %d passages", len(kept), len(context))
    return kept


@traced("grounded_generation")
def generate_grounded_answer(
    question: str,
    context: list[ContextChunk],
    subject: str | None = None,
    earlier_questions: Sequence[str] = (),
) -> GroundedAnswer:
    """The grounded-answers contract, independent of the database (plan §7).

    Given the retrieved context, produce {answer, citations, abstained} using ONLY that context.
    `subject` identifies the knowledge base's person; it is not evidence of authorship.
    Reused by both the live oracle path and the eval harness.
    """
    settings = get_settings()
    if context:
        fixed = _user_prompt(question, "", earlier_questions) + _system_prompt(
            subject,
            verification=settings.verification_enabled,
            source_facts=any(c.source_facts for c in context),
        )
        context = _fit_window(
            context,
            fixed,
            num_ctx=settings.llm_num_ctx,
            source_facts=settings.verification_enabled,
        )
    if not context:
        return GroundedAnswer(
            answer="No usable passages were found for that question.",
            citations=[],
            abstained=True,
            abstention_reason="no_context",
        )
    with stage("context_render"):
        rendered = _build_context(context, source_facts=settings.verification_enabled)
    # Resolve enabled assets before generation; missing verifier must never become a bypass.
    with stage("verifier_init"):
        verifier = get_nli() if settings.verification_enabled else None
    messages = [
        LLMMessage(
            role="system",
            content=_system_prompt(
                subject,
                verification=verifier is not None,
                source_facts=any(c.source_facts for c in context),
            ),
        ),
        LLMMessage(
            role="user",
            content=_user_prompt(question, rendered, earlier_questions),
        ),
    ]
    with stage("llm"):
        payload = ClaimsPayload if verifier is not None else _AnswerPayload
        raw = generate_contract(
            get_llm(),
            messages,
            schema=payload.model_json_schema() if settings.structured_output_enabled else None,
            temperature=0.0,
        )
    if verifier is not None:
        return verify_claims(
            raw.text,
            context,
            verifier,
            policy=VerificationPolicy(
                settings.verification_entailment_threshold,
                settings.verification_contradiction_threshold,
                settings.verification_margin,
            ),
            reject_unsupported=settings.verification_mode == "reject",
        )
    return _parse_answer(raw.text, context)


@traced("rag_answer")
def answer_question(
    session: Session,
    *,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    question: str,
    top_k: int = TOP_K,
    follow_up_to: uuid.UUID | None = None,
) -> GroundedAnswer:
    """Answer one question. Raises LookupError when `follow_up_to` isn't in this knowledge base."""
    kb_repo = KnowledgeBaseRepository(session, workspace.id)
    kb = kb_repo.get(knowledge_base_id)
    if kb is None:
        raise ProvenanceError("knowledge base no longer exists")
    content_revision = kb.content_revision
    earlier = _earlier_questions(session, workspace, knowledge_base_id, follow_up_to)
    searched = joined_question(earlier, question) if earlier else question
    checkpoint()
    retrieved = retrieve(
        session,
        workspace=workspace,
        knowledge_base_id=knowledge_base_id,
        query=searched,
        top_k=top_k,
    )
    checkpoint()
    context = [
        ContextChunk(
            chunk_id=str(c.chunk_id),
            document_id=str(c.document_id),
            text=c.text,
            title=c.title,
            url=c.url,
            source=c.source,
            source_facts=c.source_facts,
        )
        for c in retrieved
    ]
    subject = kb.subject_person_name if kb else None
    result = generate_grounded_answer(question, context, subject=subject, earlier_questions=earlier)
    result.searched_question = searched if earlier else None
    # Nothing is saved for a caller that has gone away.
    checkpoint()
    with stage("qa_log"):
        try:
            kb_repo.require_revision(knowledge_base_id, content_revision)
        except StaleKnowledgeError as exc:
            raise ProvenanceError(
                "source material changed while generating the answer; retry"
            ) from exc
        _log(
            session,
            workspace,
            knowledge_base_id,
            question,
            result,
            content_revision,
            follow_up_to=follow_up_to,
        )
    return result


def _earlier_questions(
    session: Session,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    follow_up_to: uuid.UUID | None,
) -> list[str]:
    """The questions this one follows, oldest first, read only from this knowledge base."""
    repo = QaQueryRepository(session, workspace.id)
    questions: list[str] = []
    query_id = follow_up_to
    while query_id is not None and len(questions) < MAX_EARLIER_QUESTIONS:
        row = repo.get(knowledge_base_id, query_id)
        if row is None:
            if not questions:
                raise LookupError("earlier answer not found")
            break
        questions.insert(0, row.question)
        parent = (row.assessment_json or {}).get("follow_up_to")
        query_id = uuid.UUID(parent) if parent else None
    return questions


class _AnswerPayload(BaseModel):
    """Strict model-output schema; valid references still do not prove claim support."""

    model_config = ConfigDict(strict=True, extra="forbid")

    answer: str
    citations: list[int]
    abstained: bool


def _abstain(reason: AbstentionReason) -> GroundedAnswer:
    return GroundedAnswer(
        answer="I could not produce a verified answer from the available sources.",
        citations=[],
        abstained=True,
        abstention_reason=reason,
    )


def _parse_answer(raw_text: str, chunks: list[ContextChunk]) -> GroundedAnswer:
    try:
        data = _AnswerPayload.model_validate_json(raw_text)
    except ValidationError:
        logger.warning("grounded answer rejected: invalid response schema")
        return _abstain("invalid_output")

    if data.abstained:
        return _abstain("model_abstained")

    answer_text = data.answer.strip()
    if (
        not answer_text
        or not data.citations
        or any(idx < 1 or idx > len(chunks) for idx in data.citations)
    ):
        logger.warning("grounded answer rejected: empty answer or invalid citation references")
        return _abstain("invalid_output")

    citations: list[Citation] = []
    for idx in dict.fromkeys(data.citations):
        c = chunks[idx - 1]
        citations.append(
            Citation(
                chunk_id=str(c.chunk_id),
                document_id=str(c.document_id),
                title=c.title,
                url=c.url,
                snippet=c.text[:240],
                source=c.source,
            )
        )
    return GroundedAnswer(answer=answer_text, citations=citations, abstained=False)


def _log(
    session: Session,
    workspace: Workspace,
    knowledge_base_id: uuid.UUID,
    question: str,
    result: GroundedAnswer,
    content_revision: int | None = None,
    *,
    follow_up_to: uuid.UUID | None = None,
) -> None:
    from ai.nli import MODEL_ID, MODEL_REVISION

    settings = get_settings()
    row = QaQueryRepository(session, workspace.id).record(
        knowledge_base_id=knowledge_base_id,
        question=question,
        answer=result.answer,
        citations=[c.model_dump() for c in result.citations],
        abstained=result.abstained,
        content_revision=content_revision,
        assessment={
            "contract_version": "kt-answer-assessment-v1",
            "answer": result.model_dump(mode="json"),
            "verification_enabled": settings.verification_enabled,
            "structured_output_requested": settings.structured_output_enabled,
            "generation_model": settings.llm_model,
            "verification_mode": settings.verification_mode
            if settings.verification_enabled
            else None,
            "follow_up_to": str(follow_up_to) if follow_up_to else None,
            "nli_model": MODEL_ID if settings.verification_enabled else None,
            "nli_revision": MODEL_REVISION if settings.verification_enabled else None,
            "policy": {
                "entailment_threshold": settings.verification_entailment_threshold,
                "contradiction_threshold": settings.verification_contradiction_threshold,
                "margin": settings.verification_margin,
            }
            if settings.verification_enabled
            else None,
        },
    )
    session.commit()
    result.query_id = str(row.id)
