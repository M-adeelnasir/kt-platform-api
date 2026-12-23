"""Workspace-scoped repositories — the only sanctioned way to read/write Postgres.

Every scoped repository takes a `workspace_id` in its constructor and injects it into every
query, so no caller can accidentally cross the tenant boundary (plan §3, §10). Raw queries
elsewhere in the codebase are forbidden.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import Select, and_, case, func, or_, select, update
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from data.models import (
    AuditLog,
    Chunk,
    Document,
    Employee,
    Interview,
    InterviewMessage,
    KnowledgeBase,
    KnowledgeItem,
    Member,
    QaQuery,
    RepositorySnapshot,
    Source,
    Workspace,
)


def _current_evidence() -> ColumnElement[bool]:
    return and_(
        Document.deleted_at.is_(None),
        or_(
            and_(Document.snapshot_id.is_(None), Source.type != "repository_snapshot"),
            and_(
                Source.type == "repository_snapshot",
                RepositorySnapshot.state == "ready",
                RepositorySnapshot.source_id == Source.id,
                RepositorySnapshot.workspace_id == Source.workspace_id,
                RepositorySnapshot.commit_sha == Source.sync_cursor,
            ),
        ),
    )


class StaleKnowledgeError(RuntimeError):
    pass


class WorkspaceRepository:
    """Workspace itself is not workspace-scoped (it IS the workspace), so it stands apart.

    In the single-workspace MVP, `get_default()` returns the one seeded row.
    """

    def __init__(self, session: Session) -> None:
        self._session = session

    def get(self, workspace_id: uuid.UUID) -> Workspace | None:
        return self._session.get(Workspace, workspace_id)

    def get_default(self) -> Workspace | None:
        """The single seeded workspace (MVP). Returns the earliest-created workspace row."""
        stmt = select(Workspace).order_by(Workspace.created_at.asc()).limit(1)
        return self._session.scalars(stmt).first()

    def list_all(self) -> Sequence[Workspace]:
        """All workspaces — for system-level background jobs (e.g. the sync poller)."""
        return self._session.scalars(select(Workspace)).all()

    def create(self, name: str, pinecone_namespace: str) -> Workspace:
        ws = Workspace(name=name, pinecone_namespace=pinecone_namespace)
        self._session.add(ws)
        self._session.flush()
        return ws


class ScopedRepository:
    """Base for all tenant-scoped repositories. Binds a session + a mandatory workspace_id."""

    def __init__(self, session: Session, workspace_id: uuid.UUID) -> None:
        self._session = session
        self.workspace_id = workspace_id


class MemberRepository(ScopedRepository):
    def get_by_external_user_id(self, external_user_id: str) -> Member | None:
        stmt = select(Member).where(
            Member.workspace_id == self.workspace_id,
            Member.external_user_id == external_user_id,
        )
        return self._session.scalars(stmt).first()

    def get_default(self) -> Member | None:
        """The earliest-created member of this workspace (the seeded MVP member)."""
        stmt = (
            select(Member)
            .where(Member.workspace_id == self.workspace_id)
            .order_by(Member.created_at.asc())
            .limit(1)
        )
        return self._session.scalars(stmt).first()

    def upsert(
        self,
        external_user_id: str,
        role: str = "member",
        name: str | None = None,
        email: str | None = None,
    ) -> Member:
        existing = self.get_by_external_user_id(external_user_id)
        if existing is not None:
            return existing
        member = Member(
            workspace_id=self.workspace_id,
            external_user_id=external_user_id,
            role=role,
            name=name,
            email=email,
        )
        self._session.add(member)
        self._session.flush()
        return member

    def list(self) -> Sequence[Member]:
        stmt = select(Member).where(Member.workspace_id == self.workspace_id)
        return self._session.scalars(stmt).all()


class KnowledgeBaseRepository(ScopedRepository):
    def list(self) -> Sequence[KnowledgeBase]:
        stmt = (
            select(KnowledgeBase)
            .where(KnowledgeBase.workspace_id == self.workspace_id)
            .order_by(KnowledgeBase.created_at.desc())
        )
        return self._session.scalars(stmt).all()

    def get(self, kb_id: uuid.UUID, *, lock: bool = False) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.workspace_id == self.workspace_id,
            KnowledgeBase.id == kb_id,
        )
        if lock:
            # PostgreSQL NO KEY UPDATE serializes revisions without blocking FK key-share reads.
            stmt = stmt.with_for_update(key_share=True).execution_options(populate_existing=True)
        return self._session.scalars(stmt).first()

    def touch_content(self, kb_id: uuid.UUID) -> int:
        revision = self._session.execute(
            update(KnowledgeBase)
            .where(
                KnowledgeBase.workspace_id == self.workspace_id,
                KnowledgeBase.id == kb_id,
            )
            .values(content_revision=KnowledgeBase.content_revision + 1)
            .returning(KnowledgeBase.content_revision)
        ).scalar_one_or_none()
        if revision is None:
            raise ValueError("knowledge base not found")
        return int(revision)

    def require_revision(self, kb_id: uuid.UUID, expected: int) -> None:
        kb = self.get(kb_id, lock=True)
        if kb is None or kb.content_revision != expected:
            raise StaleKnowledgeError("source material changed; regenerate knowledge artifacts")

    def get_by_employee(self, employee_id: uuid.UUID) -> KnowledgeBase | None:
        stmt = select(KnowledgeBase).where(
            KnowledgeBase.workspace_id == self.workspace_id,
            KnowledgeBase.employee_id == employee_id,
        )
        return self._session.scalars(stmt).first()

    def create(
        self, subject_person_name: str, employee_id: uuid.UUID | None = None
    ) -> KnowledgeBase:
        kb = KnowledgeBase(
            workspace_id=self.workspace_id,
            subject_person_name=subject_person_name,
            employee_id=employee_id,
        )
        self._session.add(kb)
        self._session.flush()
        return kb


class AuditLogRepository(ScopedRepository):
    def record(
        self,
        *,
        action: str,
        actor_member_id: uuid.UUID | None = None,
        target: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> AuditLog:
        entry = AuditLog(
            workspace_id=self.workspace_id,
            actor_member_id=actor_member_id,
            action=action,
            target=target,
            metadata_json=metadata or {},
        )
        self._session.add(entry)
        self._session.flush()
        return entry


class EmployeeRepository(ScopedRepository):
    VALID_STATUSES = ("active", "on_notice", "departed")

    def list(self) -> Sequence[Employee]:
        stmt = (
            select(Employee)
            .where(Employee.workspace_id == self.workspace_id)
            .order_by(Employee.created_at.desc())
        )
        return self._session.scalars(stmt).all()

    def get(self, employee_id: uuid.UUID) -> Employee | None:
        stmt = select(Employee).where(
            Employee.workspace_id == self.workspace_id, Employee.id == employee_id
        )
        return self._session.scalars(stmt).first()

    def get_by_email(self, email: str) -> Employee | None:
        stmt = select(Employee).where(
            Employee.workspace_id == self.workspace_id, Employee.email == email
        )
        return self._session.scalars(stmt).first()

    def create(
        self,
        *,
        name: str,
        email: str,
        title: str | None = None,
        github_username: str | None = None,
        status: str = "active",
        connectors: Sequence[str] | None = None,
    ) -> Employee:
        employee = Employee(
            workspace_id=self.workspace_id,
            name=name,
            email=email,
            title=title,
            github_username=github_username,
            status=status,
            connectors=list(connectors) if connectors is not None else [],
        )
        self._session.add(employee)
        self._session.flush()
        return employee

    def update(
        self,
        employee: Employee,
        *,
        name: str | None = None,
        email: str | None = None,
        title: str | None = None,
        github_username: str | None = None,
        connectors: Sequence[str] | None = None,
    ) -> Employee:
        """Patch the provided fields (None means 'leave unchanged')."""
        if name is not None:
            employee.name = name
        if email is not None:
            employee.email = email
        if title is not None:
            employee.title = title
        if github_username is not None:
            employee.github_username = github_username
        if connectors is not None:
            employee.connectors = list(connectors)
        self._session.flush()
        return employee


class SourceRepository(ScopedRepository):
    def create(
        self, knowledge_base_id: uuid.UUID, type: str, config: dict[str, object] | None = None
    ) -> Source:
        source = Source(
            workspace_id=self.workspace_id,
            knowledge_base_id=knowledge_base_id,
            type=type,
            config_json=config or {},
        )
        self._session.add(source)
        self._session.flush()
        return source

    def get(self, source_id: uuid.UUID, *, lock: bool = False) -> Source | None:
        stmt = select(Source).where(
            Source.workspace_id == self.workspace_id, Source.id == source_id
        )
        if lock:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return self._session.scalars(stmt).first()

    def list_for_kb(self, knowledge_base_id: uuid.UUID) -> Sequence[Source]:
        stmt = select(Source).where(
            Source.workspace_id == self.workspace_id,
            Source.knowledge_base_id == knowledge_base_id,
        )
        return self._session.scalars(stmt).all()

    def list_connected(self) -> Sequence[Source]:
        """Sources that have stored tokens (i.e. ready to sync) — for the poller."""
        stmt = select(Source).where(
            Source.workspace_id == self.workspace_id,
            Source.encrypted_tokens.isnot(None),
        )
        return self._session.scalars(stmt).all()

    def list_all(self) -> Sequence[Source]:
        """All sources in the workspace (for dashboard connector aggregation)."""
        stmt = select(Source).where(Source.workspace_id == self.workspace_id)
        return self._session.scalars(stmt).all()

    def get_or_create(self, knowledge_base_id: uuid.UUID, type: str) -> Source:
        """Find-or-create the single source of `type` for a knowledge base (e.g. 'upload')."""
        stmt = select(Source).where(
            Source.workspace_id == self.workspace_id,
            Source.knowledge_base_id == knowledge_base_id,
            Source.type == type,
        )
        existing = self._session.scalars(stmt).first()
        if existing is not None:
            return existing
        return self.create(knowledge_base_id=knowledge_base_id, type=type)


@dataclass(frozen=True)
class DocumentSearchContext:
    id: uuid.UUID
    title: str | None
    markdown: str | None


class DocumentRepository(ScopedRepository):
    def search_documents(
        self,
        knowledge_base_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID],
        *,
        max_markdown_characters: int,
    ) -> dict[uuid.UUID, DocumentSearchContext]:
        """Bound text in SQL; only explicit Markdown documents need source for sections."""
        if not document_ids:
            return {}
        if max_markdown_characters < 1:
            raise ValueError("Markdown character budget must be positive")
        markdown = or_(
            func.lower(Document.external_id).endswith(".md"),
            func.lower(Document.external_id).endswith(".markdown"),
            func.lower(Document.title).endswith(".md"),
            func.lower(Document.title).endswith(".markdown"),
        )
        stmt = (
            select(
                Document.id,
                func.substr(Document.title, 1, 512),
                case((markdown, func.substr(Document.text, 1, max_markdown_characters + 1))),
            )
            .join(Source, Document.source_id == Source.id)
            .join(KnowledgeBase, Source.knowledge_base_id == KnowledgeBase.id)
            .outerjoin(RepositorySnapshot, Document.snapshot_id == RepositorySnapshot.id)
            .where(
                Document.workspace_id == self.workspace_id,
                Source.workspace_id == self.workspace_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                Source.knowledge_base_id == knowledge_base_id,
                Document.id.in_(list(document_ids)),
                _current_evidence(),
            )
        )
        return {
            cid: DocumentSearchContext(cid, title, body)
            for cid, title, body in self._session.execute(stmt)
        }

    def create(
        self,
        source_id: uuid.UUID,
        external_id: str,
        text: str,
        title: str | None = None,
        author: str | None = None,
        url: str | None = None,
        document_id: uuid.UUID | None = None,
    ) -> Document:
        doc = Document(
            **({"id": document_id} if document_id is not None else {}),
            workspace_id=self.workspace_id,
            source_id=source_id,
            external_id=external_id,
            title=title,
            author=author,
            url=url,
            text=text,
        )
        self._session.add(doc)
        self._session.flush()
        return doc

    def get(self, document_id: uuid.UUID) -> Document | None:
        stmt = select(Document).where(
            Document.workspace_id == self.workspace_id, Document.id == document_id
        )
        return self._session.scalars(stmt).first()

    def get_by_external(self, source_id: uuid.UUID, external_id: str) -> Document | None:
        stmt = select(Document).where(
            Document.workspace_id == self.workspace_id,
            Document.source_id == source_id,
            Document.external_id == external_id,
        )
        return self._session.scalars(stmt.execution_options(populate_existing=True)).first()

    def list_for_kb(self, knowledge_base_id: uuid.UUID) -> Sequence[Document]:
        """Current scoped documents for interview/synthesis; historical evidence is explicit."""
        stmt = (
            select(Document)
            .join(Source, Document.source_id == Source.id)
            .join(KnowledgeBase, Source.knowledge_base_id == KnowledgeBase.id)
            .outerjoin(RepositorySnapshot, Document.snapshot_id == RepositorySnapshot.id)
            .where(
                Document.workspace_id == self.workspace_id,
                Source.workspace_id == self.workspace_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                Source.knowledge_base_id == knowledge_base_id,
                _current_evidence(),
            )
            .order_by(Document.created_at.desc())
        )
        return self._session.scalars(stmt).all()


class ChunkRepository(ScopedRepository):
    def get_by_positions(
        self,
        knowledge_base_id: uuid.UUID,
        positions: Sequence[tuple[uuid.UUID, int]],
    ) -> Sequence[Chunk]:
        """Fetch exact document/ordinal pairs with the full authoritative KB scope."""
        keys = set(positions)
        if not keys:
            return []
        if any(ordinal < 0 for _, ordinal in keys):
            raise ValueError("chunk ordinal must be non-negative")
        ranges = [and_(Chunk.document_id == doc, Chunk.ordinal == ordinal) for doc, ordinal in keys]
        stmt = (
            self._for_kb(knowledge_base_id)
            .where(or_(*ranges))
            .order_by(
                Chunk.document_id,
                Chunk.ordinal,
            )
            .limit(len(keys))
        )
        return self._session.scalars(stmt).all()

    def add(
        self,
        document_id: uuid.UUID,
        ordinal: int,
        text: str,
        token_count: int | None = None,
        chunk_id: uuid.UUID | None = None,
    ) -> Chunk:
        chunk = Chunk(
            **({"id": chunk_id} if chunk_id is not None else {}),
            workspace_id=self.workspace_id,
            document_id=document_id,
            ordinal=ordinal,
            text=text,
            token_count=token_count,
        )
        self._session.add(chunk)
        self._session.flush()
        return chunk

    def for_document(self, knowledge_base_id: uuid.UUID, document_id: uuid.UUID) -> Sequence[Chunk]:
        rows = self._session.scalars(
            self._for_kb(knowledge_base_id)
            .where(
                Chunk.document_id == document_id,
            )
            .order_by(Chunk.ordinal)
            .limit(2049)
        ).all()
        if len(rows) > 2048:
            raise ValueError("document chunk cleanup budget exceeded")
        return rows

    def existing_ids(self, ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
        return set(
            self._session.scalars(
                select(Chunk.id).where(
                    Chunk.workspace_id == self.workspace_id,
                    Chunk.id.in_(ids),
                )
            ).all()
        )

    def _for_kb(
        self, knowledge_base_id: uuid.UUID, *, current_only: bool = True
    ) -> Select[tuple[Chunk]]:
        stmt = (
            select(Chunk)
            .join(Document, Chunk.document_id == Document.id)
            .join(Source, Document.source_id == Source.id)
            .join(KnowledgeBase, Source.knowledge_base_id == KnowledgeBase.id)
            .outerjoin(RepositorySnapshot, Document.snapshot_id == RepositorySnapshot.id)
            .where(
                Chunk.workspace_id == self.workspace_id,
                Document.workspace_id == self.workspace_id,
                Source.workspace_id == self.workspace_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                Source.knowledge_base_id == knowledge_base_id,
            )
        )
        return stmt.where(_current_evidence()) if current_only else stmt

    def evidence_rows(
        self,
        knowledge_base_id: uuid.UUID,
        chunk_ids: Sequence[uuid.UUID],
        *,
        current_only: bool = True,
    ) -> list[tuple[Chunk, Document, RepositorySnapshot | None]]:
        if not chunk_ids:
            return []
        stmt = (
            self._for_kb(knowledge_base_id, current_only=current_only)
            .add_columns(
                Document,
                RepositorySnapshot,
            )
            .where(Chunk.id.in_(list(chunk_ids)))
        )
        return [
            (chunk, document, snapshot) for chunk, document, snapshot in self._session.execute(stmt)
        ]

    def count_for_kb(self, knowledge_base_id: uuid.UUID, *, limit: int) -> int:
        """Current chunk count up to `limit`; ask for one more than a budget to detect overflow."""
        if type(limit) is not int or limit < 1:
            raise ValueError("chunk limit must be a positive integer")
        bounded = self._for_kb(knowledge_base_id).with_only_columns(Chunk.id).limit(limit)
        return int(self._session.scalar(select(func.count()).select_from(bounded.subquery())) or 0)

    def list_for_kb(self, knowledge_base_id: uuid.UUID, *, limit: int) -> Sequence[Chunk]:
        if type(limit) is not int or limit < 1:
            raise ValueError("chunk limit must be a positive integer")
        stmt = self._for_kb(knowledge_base_id).order_by(Chunk.id).limit(limit)
        return self._session.scalars(stmt).all()

    def symbol_candidates(
        self,
        knowledge_base_id: uuid.UUID,
        *,
        name: str,
        limit: int,
        path: str | None = None,
        source_id: uuid.UUID | None = None,
    ) -> Sequence[Chunk]:
        if not name or not 1 <= limit <= 33:
            raise ValueError("invalid symbol candidate limits")
        stmt = self._for_kb(knowledge_base_id).where(
            Source.type == "repository_snapshot",
            func.lower(Document.repository_path).endswith(".py"),
            Chunk.text.contains(name.rsplit(".", 1)[-1], autoescape=True),
        )
        if path is not None:
            stmt = stmt.where(Document.repository_path == path)
        if source_id is not None:
            stmt = stmt.where(Source.id == source_id)
        return self._session.scalars(
            stmt.order_by(Document.repository_path, Chunk.ordinal, Chunk.id).limit(limit)
        ).all()

    def reference_documents(
        self, knowledge_base_id: uuid.UUID, source_id: uuid.UUID, *, limit: int
    ) -> list[tuple[uuid.UUID, str, str, str | None, str]]:
        """Python files of one current repository source that have indexed chunks.

        Rows are (document ID, path, text, content SHA-256, commit), without chunk joins, so a
        whole source can be screened before any chunk is materialized.
        """
        stmt = (
            self._for_kb(knowledge_base_id)
            .where(
                Source.id == source_id,
                Source.type == "repository_snapshot",
                func.lower(Document.repository_path).endswith(".py"),
            )
            .with_only_columns(
                Document.id,
                Document.repository_path,
                Document.text,
                Document.content_sha256,
                RepositorySnapshot.commit_sha,
            )
            .distinct()
            .order_by(Document.repository_path, Document.id)
            .limit(limit)
        )
        return [
            (document_id, path or "", text or "", digest, commit)
            for document_id, path, text, digest, commit in self._session.execute(stmt)
        ]

    def reference_candidates(
        self,
        knowledge_base_id: uuid.UUID,
        source_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID],
        *,
        limit: int,
    ) -> Sequence[Chunk]:
        """Current chunks of selected files; pass one more than the budget to detect overflow."""
        if not document_ids:
            return []
        stmt = (
            self._for_kb(knowledge_base_id)
            .where(
                Source.id == source_id,
                Source.type == "repository_snapshot",
                Document.id.in_(list(document_ids)),
            )
            .order_by(Document.repository_path, Chunk.ordinal, Chunk.id)
            .limit(limit)
        )
        return self._session.scalars(stmt).all()

    def code_search_candidates(
        self,
        knowledge_base_id: uuid.UUID,
        *,
        source_id: uuid.UUID | None = None,
        path: str | None = None,
        path_prefix: str | None = None,
    ) -> list[tuple[Chunk, Document, RepositorySnapshot]]:
        stmt = (
            self._for_kb(knowledge_base_id)
            .add_columns(Document, RepositorySnapshot)
            .where(
                Source.type == "repository_snapshot",
                func.lower(Document.repository_path).endswith(".py"),
            )
        )
        if source_id is not None:
            stmt = stmt.where(Source.id == source_id)
        if path is not None:
            stmt = stmt.where(Document.repository_path == path)
        if path_prefix is not None:
            stmt = stmt.where(
                Document.repository_path.startswith(path_prefix + "/", autoescape=True)
            )
        return [
            (c, d, s)
            for c, d, s in self._session.execute(
                stmt.order_by(Source.id, Document.repository_path, Chunk.ordinal, Chunk.id).limit(
                    257
                )
            )
        ]

    def get_many(
        self, chunk_ids: Sequence[uuid.UUID], *, knowledge_base_id: uuid.UUID | None = None
    ) -> dict[uuid.UUID, Chunk]:
        """Fetch chunks by id (workspace-scoped), keyed by id for easy lookup after retrieval."""
        if not chunk_ids:
            return {}
        stmt = self._for_kb(knowledge_base_id) if knowledge_base_id is not None else select(Chunk)
        stmt = stmt.where(Chunk.workspace_id == self.workspace_id, Chunk.id.in_(list(chunk_ids)))
        return {c.id: c for c in self._session.scalars(stmt).all()}


class QaQueryRepository(ScopedRepository):
    def record(
        self,
        *,
        knowledge_base_id: uuid.UUID,
        question: str,
        answer: str | None,
        citations: list[dict[str, object]],
        abstained: bool,
        content_revision: int | None = None,
        assessment: dict[str, object] | None = None,
    ) -> QaQuery:
        row = QaQuery(
            workspace_id=self.workspace_id,
            knowledge_base_id=knowledge_base_id,
            question=question,
            answer=answer,
            citations_json=citations,
            abstained=abstained,
            content_revision=content_revision,
            assessment_json=assessment,
        )
        self._session.add(row)
        self._session.flush()
        return row

    def get(self, kb_id: uuid.UUID, query_id: uuid.UUID) -> QaQuery | None:
        return self._session.scalar(
            select(QaQuery).where(
                QaQuery.workspace_id == self.workspace_id,
                QaQuery.knowledge_base_id == kb_id,
                QaQuery.id == query_id,
            )
        )

    def history(
        self, kb_id: uuid.UUID, *, before: uuid.UUID | None = None, limit: int = 20
    ) -> Sequence[QaQuery]:
        if not 1 <= limit <= 50:
            raise ValueError("history limit must be between 1 and 50")
        stmt = select(QaQuery).where(
            QaQuery.workspace_id == self.workspace_id, QaQuery.knowledge_base_id == kb_id
        )
        if before is not None:
            boundary = (
                select(QaQuery.created_at)
                .where(
                    QaQuery.workspace_id == self.workspace_id,
                    QaQuery.knowledge_base_id == kb_id,
                    QaQuery.id == before,
                )
                .correlate(None)
                .scalar_subquery()
            )
            stmt = stmt.where(
                or_(
                    QaQuery.created_at < boundary,
                    and_(QaQuery.created_at == boundary, QaQuery.id < before),
                )
            )
        return self._session.scalars(
            stmt.order_by(QaQuery.created_at.desc(), QaQuery.id.desc()).limit(limit + 1)
        ).all()

    def list_all(self) -> Sequence[QaQuery]:
        """All oracle interactions in the workspace (newest first) — feeds analytics."""
        stmt = (
            select(QaQuery)
            .where(QaQuery.workspace_id == self.workspace_id)
            .order_by(QaQuery.created_at.desc())
        )
        return self._session.scalars(stmt).all()

    def list_for_kb(self, kb_id: uuid.UUID, *, abstained_only: bool = False) -> Sequence[QaQuery]:
        """Oracle interactions for one KB (newest first). `abstained_only` for gap detection."""
        conds = [QaQuery.workspace_id == self.workspace_id, QaQuery.knowledge_base_id == kb_id]
        if abstained_only:
            conds.append(QaQuery.abstained.is_(True))
        stmt = select(QaQuery).where(*conds).order_by(QaQuery.created_at.desc())
        return self._session.scalars(stmt).all()


class InterviewRepository(ScopedRepository):
    def create(self, knowledge_base_id: uuid.UUID) -> Interview:
        iv = Interview(workspace_id=self.workspace_id, knowledge_base_id=knowledge_base_id)
        self._session.add(iv)
        self._session.flush()
        return iv

    def get(self, interview_id: uuid.UUID) -> Interview | None:
        stmt = select(Interview).where(
            Interview.workspace_id == self.workspace_id, Interview.id == interview_id
        )
        return self._session.scalars(stmt).first()

    def list_for_kb(self, knowledge_base_id: uuid.UUID) -> Sequence[Interview]:
        stmt = (
            select(Interview)
            .where(
                Interview.workspace_id == self.workspace_id,
                Interview.knowledge_base_id == knowledge_base_id,
            )
            .order_by(Interview.created_at.desc())
        )
        return self._session.scalars(stmt).all()


class KnowledgeItemRepository(ScopedRepository):
    def create(
        self,
        *,
        knowledge_base_id: uuid.UUID,
        kind: str,
        title: str,
        body: str,
        source_refs: list[dict[str, object]] | None = None,
        content_revision: int | None = None,
    ) -> KnowledgeItem:
        kb = KnowledgeBaseRepository(self._session, self.workspace_id).get(knowledge_base_id)
        if kb is None:
            raise ValueError("knowledge base not found")
        item = KnowledgeItem(
            content_revision=kb.content_revision if content_revision is None else content_revision,
            workspace_id=self.workspace_id,
            knowledge_base_id=knowledge_base_id,
            kind=kind,
            title=title,
            body=body,
            source_refs_json=source_refs or [],
        )
        self._session.add(item)
        self._session.flush()
        return item

    def list_for_kb(self, knowledge_base_id: uuid.UUID) -> Sequence[KnowledgeItem]:
        stmt = (
            select(KnowledgeItem)
            .join(KnowledgeBase, KnowledgeItem.knowledge_base_id == KnowledgeBase.id)
            .where(
                KnowledgeItem.workspace_id == self.workspace_id,
                KnowledgeItem.knowledge_base_id == knowledge_base_id,
                KnowledgeBase.workspace_id == self.workspace_id,
                KnowledgeItem.content_revision == KnowledgeBase.content_revision,
            )
            .order_by(KnowledgeItem.created_at.asc())
        )
        return self._session.scalars(stmt).all()

    def delete_for_kb(self, knowledge_base_id: uuid.UUID) -> None:
        """Clear prior synthesis so a re-run regenerates fresh."""
        for item in self.list_for_kb(knowledge_base_id):
            self._session.delete(item)
        self._session.flush()


class InterviewMessageRepository(ScopedRepository):
    def add(self, interview_id: uuid.UUID, role: str, content: str) -> InterviewMessage:
        msg = InterviewMessage(
            workspace_id=self.workspace_id,
            interview_id=interview_id,
            role=role,
            content=content,
        )
        self._session.add(msg)
        self._session.flush()
        return msg

    def list(self, interview_id: uuid.UUID) -> Sequence[InterviewMessage]:
        stmt = (
            select(InterviewMessage)
            .where(
                InterviewMessage.workspace_id == self.workspace_id,
                InterviewMessage.interview_id == interview_id,
            )
            .order_by(InterviewMessage.created_at.asc())
        )
        return self._session.scalars(stmt).all()
