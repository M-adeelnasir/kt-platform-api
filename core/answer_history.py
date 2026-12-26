"""Revision-aware, scoped answer history for the product UI and audit tools."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from ai.types import GroundedAnswer
from data.repositories import KnowledgeBaseRepository, QaQueryRepository


class AnswerAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    contract_version: Literal["kt-answer-assessment-v1"]
    answer: GroundedAnswer
    structured_output_requested: bool = False
    verification_enabled: bool
    generation_model: str
    nli_model: str | None
    nli_revision: str | None
    policy: dict[str, float] | None
    verification_mode: Literal["reject", "report"] | None = None
    follow_up_to: uuid.UUID | None = None


class AnswerHistoryItem(BaseModel):
    query_id: uuid.UUID
    question: str
    answer: str | None
    abstained: bool
    created_at: datetime
    content_revision: int | None
    is_current: bool | None
    assessment: AnswerAssessment | None


class AnswerHistoryPage(BaseModel):
    contract_version: Literal["kt-answer-history-v1"] = "kt-answer-history-v1"
    items: list[AnswerHistoryItem] = Field(max_length=50)
    next_cursor: uuid.UUID | None = None


def answer_history(
    session: Session,
    *,
    workspace_id: uuid.UUID,
    kb_id: uuid.UUID,
    before: uuid.UUID | None = None,
    limit: int = 20,
) -> AnswerHistoryPage:
    kb = KnowledgeBaseRepository(session, workspace_id).get(kb_id)
    if kb is None:
        raise LookupError("knowledge base not found")
    repo = QaQueryRepository(session, workspace_id)
    boundary = None
    if before is not None:
        row = repo.get(kb_id, before)
        if row is None:
            raise LookupError("answer cursor not found")
        boundary = row.id
    rows = repo.history(kb_id, before=boundary, limit=limit)
    items = []
    for row in rows[:limit]:
        payload: dict[str, Any] | None = row.assessment_json
        assessment = AnswerAssessment.model_validate(payload) if payload is not None else None
        if assessment is not None:
            assessment.answer.query_id = str(row.id)
        items.append(
            AnswerHistoryItem(
                query_id=row.id,
                question=row.question,
                answer=row.answer,
                abstained=row.abstained,
                created_at=row.created_at,
                content_revision=row.content_revision,
                is_current=(row.content_revision == kb.content_revision)
                if row.content_revision is not None
                else None,
                assessment=assessment,
            )
        )
    return AnswerHistoryPage(
        items=items, next_cursor=rows[limit - 1].id if len(rows) > limit else None
    )
