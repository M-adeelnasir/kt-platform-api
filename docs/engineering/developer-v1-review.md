# KT developer v1 — development-label review

Generated from the frozen dataset. Source checked by Codex; independent human review remains pending. The six reserved test questions are omitted here.

Snapshot SHA-256: `5d4fe3f857eb4686ef881480585e8c6fc807a6abf7ad0d035d2c775708bb93ab`. Source is a dirty working-tree snapshot, not exactly its parent Git revision.

## kt-001 — architecture

How does a knowledge-base question restrict dense search to its workspace and KB?

Expected claims:

- The workspace supplies the vector namespace; knowledge_base_id is a metadata filter.

Evidence: `ai/rag.py:L70-L73`, grade 2. This code directly supports the stated expected behavior.

```python
        namespace=workspace.pinecone_namespace,
        top_k=top_k,
        metadata_filter={"knowledge_base_id": str(knowledge_base_id)},
    )
```

## kt-002 — debugging

What happens when search returns a vector whose chunk row has already been deleted?

Expected claims:

- The missing chunk is skipped rather than returned as evidence.

Evidence: `ai/rag.py:L84-L86`, grade 2. This code directly supports the stated expected behavior.

```python
        chunk = chunks.get(uuid.UUID(m.id))
        if chunk is None:
            continue  # vector exists but row was deleted — skip
```

Evidence: `core/connectors.py:L143-L144`, grade 0. This skips existing source documents, not orphan vectors.

```python
                if doc_repo.get_by_external(source_id, doc.external_id) is not None:
                    continue  # already ingested — idempotent re-sync
```

## kt-003 — behavior

Which operations does retrieve_candidates perform between a query string and ranked matches?

Expected claims:

- It embeds the query and calls the vector store with the namespace, cutoff and filter.

Evidence: `ai/retrieval.py:L26-L27`, grade 2. This code directly supports the stated expected behavior.

```python
    vector = embedder.embed_query(query)
    return store.query(namespace, vector, top_k=top_k, metadata_filter=metadata_filter)
```

## kt-004 — behavior

If the answer model returns malformed JSON, can the raw text become an answered response?

Expected claims:

- Schema validation fails and the parser returns a fixed abstention, not raw model text.

Evidence: `ai/rag.py:L213-L216`, grade 2. This code directly supports the stated expected behavior.

```python
        data = _AnswerPayload.model_validate_json(raw_text)
    except ValidationError:
        logger.warning("grounded answer rejected: invalid response schema")
        return _abstain()
```

Evidence: `ai/rag.py:L203-L208`, grade 2. This code directly supports the stated expected behavior.

```python
def _abstain() -> GroundedAnswer:
    return GroundedAnswer(
        answer="I could not produce a verified answer from the available sources.",
        citations=[],
        abstained=True,
    )
```

Evidence: `core/synthesis.py:L91-L92`, grade 0. The synthesis verifier's fallback is not the oracle answer parser.

```python
    Falls back to the original body if the check fails or returns nothing (never lose content
    to a flaky check)."""
```

## kt-005 — behavior

Does the oracle silently drop an out-of-range citation and retain the rest of the answer?

Expected claims:

- Any out-of-range reference rejects the entire answer with an abstention.

Evidence: `ai/rag.py:L222-L228`, grade 2. This code directly supports the stated expected behavior.

```python
    if (
        not answer_text
        or not data.citations
        or any(idx < 1 or idx > len(chunks) for idx in data.citations)
    ):
        logger.warning("grounded answer rejected: empty answer or invalid citation references")
        return _abstain()
```

## kt-006 — unanswerable

What measured entailment accuracy does KT's deployed NLI citation verifier achieve?

Unanswerable within the frozen source: The frozen source does not contain a deployed NLI verifier or its measured accuracy.

## kt-007 — architecture

How are vector IDs linked to stored chunks, and what scope metadata is attached during ingestion?

Expected claims:

- Each vector ID is the chunk UUID; metadata includes workspace, KB and document IDs.

Evidence: `core/ingest.py:L66-L72`, grade 2. This code directly supports the stated expected behavior.

```python
            id=str(chunk.id),
            values=vec,
            metadata={
                "workspace_id": str(workspace_id),
                "knowledge_base_id": str(knowledge_base_id),
                "document_id": str(doc.id),
            },
```

## kt-008 — configuration

What word-window size and overlap does text ingestion use by default?

Expected claims:

- The default is 450 words per chunk with 68 overlapping words.

Evidence: `ai/chunking.py:L11-L12`, grade 2. This code directly supports the stated expected behavior.

```python
WORDS_PER_CHUNK = 450  # ~600 tokens
OVERLAP_WORDS = 68  # ~15% overlap
```

Evidence: `core/ingest.py:L49-L49`, grade 1. The call connects the default chunker to ingestion.

```python
    pieces = chunk_text(text)
```

## kt-009 — architecture

Who owns the transaction in ingest_text versus ingest_text_standalone?

Expected claims:

- ingest_text leaves commit to its caller; the standalone wrapper uses session_scope, which commits or rolls back and closes.

Evidence: `core/ingest.py:L41-L42`, grade 2. This code directly supports the stated expected behavior.

```python
    """Ingest one text document. Caller owns the transaction (commits after)."""
    workspace_id = workspace.id
```

Evidence: `core/ingest.py:L99-L102`, grade 2. This code directly supports the stated expected behavior.

```python
    with session_scope() as session:
        workspace = WorkspaceRepository(session).get(workspace_id)
        if workspace is None:
            raise ValueError(f"workspace {workspace_id} not found")
```

Evidence: `data/db.py:L38-L46`, grade 2. This code directly supports the stated expected behavior.

```python
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


```

## kt-010 — lookup

Which task prefixes are applied to document and query inputs before Ollama embedding?

Expected claims:

- Documents get search_document: and queries get search_query:.

Evidence: `ai/embedder.py:L48-L51`, grade 2. This code directly supports the stated expected behavior.

```python
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed([f"search_query: {text}"])[0]
```

## kt-011 — configuration

Which embedding model tag and vector dimension are configured as KT defaults?

Expected claims:

- Settings default to nomic-embed-text:latest and dimension 768; these are defaults, not runtime measurements.

Evidence: `config/settings.py:L55-L56`, grade 2. This code directly supports the stated expected behavior.

```python
    embed_model: str = Field(default="nomic-embed-text:latest")
    embed_dim: int = Field(default=768)
```

## kt-012 — unanswerable

What is the measured GPU memory usage of the deployed embedding model under 100 concurrent queries?

Unanswerable within the frozen source: The source snapshot specifies model defaults but contains no such hardware/load measurement.

## kt-013 — debugging

Why can changed connector content remain stale when its external ID stays the same?

Expected claims:

- sync_source skips a document as soon as get_by_external finds the same source/external ID, without comparing content.

Evidence: `core/connectors.py:L143-L144`, grade 2. This code directly supports the stated expected behavior.

```python
                if doc_repo.get_by_external(source_id, doc.external_id) is not None:
                    continue  # already ingested — idempotent re-sync
```

## kt-014 — behavior

Does one connector document failing ingestion abort all remaining documents in the sync loop?

Expected claims:

- The loop catches each document's exception, records the error, and continues; it later stamps last_synced_at.

Evidence: `core/connectors.py:L157-L160`, grade 2. This code directly supports the stated expected behavior.

```python
        except Exception as exc:  # one doc failing shouldn't abort the whole sync
            logger.warning("ingest failed for %s: %s", doc.external_id, exc)
            stats.errors.append(f"{doc.external_id}: {exc}")

```

Evidence: `core/connectors.py:L162-L165`, grade 2. This code directly supports the stated expected behavior.

```python
    with session_scope() as session:
        src = SourceRepository(session, workspace_id).get(source_id)
        if src is not None:
            src.last_synced_at = datetime.datetime.now(UTC)
```

## kt-015 — architecture

How is the OAuth PKCE verifier carried from connection start to callback and then removed?

Expected claims:

- start_connection persists code_verifier in source.config_json; complete_connection reads and passes it to exchange_code, then clears it.

Evidence: `core/connectors.py:L63-L64`, grade 2. This code directly supports the stated expected behavior.

```python
    source.config_json = {**(source.config_json or {}), "code_verifier": code_verifier}
    session.commit()
```

Evidence: `core/connectors.py:L80-L82`, grade 2. This code directly supports the stated expected behavior.

```python
        cv = (source.config_json or {}).get("code_verifier")
        code_verifier = str(cv) if cv else None
        tokens = connector.exchange_code(code, code_verifier=code_verifier)
```

Evidence: `core/connectors.py:L93-L96`, grade 2. This code directly supports the stated expected behavior.

```python
        # Clear the one-time verifier now that it's used.
        source.config_json = {
            k: v for k, v in (source.config_json or {}).items() if k != "code_verifier"
        }
```

## kt-016 — architecture

How does the text-ingest HTTP endpoint hand work to a Celery task and then to domain ingestion?

Expected claims:

- The endpoint commits the upload source and queues ingest_text_task; the task converts string IDs to UUIDs and calls ingest_text_standalone.

Evidence: `app/routers/knowledge.py:L98-L105`, grade 2. This code directly supports the stated expected behavior.

```python
    source = SourceRepository(session, ctx.workspace_id).get_or_create(kb_id, type="upload")
    session.commit()
    async_result = ingest_text_task.delay(
        workspace_id=str(ctx.workspace_id),
        knowledge_base_id=str(kb_id),
        source_id=str(source.id),
        external_id=str(uuid.uuid4()),
        title=body.title,
```

Evidence: `jobs/tasks.py:L49-L54`, grade 2. This code directly supports the stated expected behavior.

```python
    result = ingest_text_standalone(
        workspace_id=uuid.UUID(workspace_id),
        knowledge_base_id=uuid.UUID(knowledge_base_id),
        source_id=uuid.UUID(source_id),
        external_id=external_id,
        title=title,
```

## kt-017 — configuration

Which task does Celery Beat schedule for source polling, at what default interval, and what does it enqueue?

Expected claims:

- Beat schedules jobs.poll_sources every configured sync_poll_seconds (default 300); it queues sync_source_task for connected sources across workspaces.

Evidence: `jobs/celery_app.py:L47-L48`, grade 2. This code directly supports the stated expected behavior.

```python
        "task": "jobs.poll_sources",
        "schedule": float(_settings.sync_poll_seconds),
```

Evidence: `config/settings.py:L41-L41`, grade 2. This code directly supports the stated expected behavior.

```python
    sync_poll_seconds: int = Field(default=300)
```

Evidence: `jobs/tasks.py:L91-L95`, grade 2. This code directly supports the stated expected behavior.

```python
        for ws in WorkspaceRepository(session).list_all():
            for src in SourceRepository(session, ws.id).list_connected():
                sync_source_task.delay(str(ws.id), str(src.id))
                enqueued += 1
    return {"enqueued": enqueued}
```

## kt-018 — unanswerable

What sustained production ingestion throughput and availability SLO have been measured for KT?

Unanswerable within the frozen source: Task wiring is present, but the frozen source contains no production throughput study or availability commitment.

## kt-019 — architecture

Which workspace and member does the current request context choose without an external identity provider?

Expected claims:

- It resolves the default workspace then that workspace's default member; repository ordering selects the earliest-created rows.

Evidence: `app/deps.py:L40-L40`, grade 2. This code directly supports the stated expected behavior.

```python
    workspace = WorkspaceRepository(session).get_default()
```

Evidence: `app/deps.py:L47-L47`, grade 2. This code directly supports the stated expected behavior.

```python
    member = MemberRepository(session, workspace.id).get_default()
```

Evidence: `data/repositories.py:L46-L47`, grade 2. This code directly supports the stated expected behavior.

```python
        stmt = select(Workspace).order_by(Workspace.created_at.asc()).limit(1)
        return self._session.scalars(stmt).first()
```

Evidence: `data/repositories.py:L79-L84`, grade 2. This code directly supports the stated expected behavior.

```python
            select(Member)
            .where(Member.workspace_id == self.workspace_id)
            .order_by(Member.created_at.asc())
            .limit(1)
        )
        return self._session.scalars(stmt).first()
```

## kt-020 — debugging

What HTTP error does request-context resolution return when the seed workspace or member is missing?

Expected claims:

- Both missing-row paths raise HTTP 500 and instruct the caller to run alembic upgrade head.

Evidence: `app/deps.py:L41-L47`, grade 2. This code directly supports the stated expected behavior.

```python
    if workspace is None:
        # The seed migration should have created this. Fail loudly rather than guess.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No workspace is seeded. Run `alembic upgrade head`.",
        )
    member = MemberRepository(session, workspace.id).get_default()
```

Evidence: `app/deps.py:L48-L53`, grade 2. This code directly supports the stated expected behavior.

```python
    if member is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No member is seeded. Run `alembic upgrade head`.",
        )
    return RequestContext(workspace=workspace, member=member)
```

## kt-021 — unanswerable

Which production OIDC issuer and audience does KT currently verify for user requests?

Unanswerable within the frozen source: This snapshot uses a seeded request identity and does not specify a production OIDC issuer/audience.

## kt-022 — behavior

In what order does the successor onboarding view present synthesized artifact kinds?

Expected claims:

- overview, glossary, gotcha, then gap; unrecognized kinds sort last.

Evidence: `core/onboarding.py:L32-L32`, grade 2. This code directly supports the stated expected behavior.

```python
ARTIFACT_ORDER = ["overview", "glossary", "gotcha", "gap"]
```

Evidence: `core/onboarding.py:L73-L76`, grade 2. This code directly supports the stated expected behavior.

```python
    return sorted(
        items,
        key=lambda i: ARTIFACT_ORDER.index(i.kind) if i.kind in ARTIFACT_ORDER else 99,
    )
```

## kt-023 — behavior

How are repeated unanswered oracle questions normalized, grouped, and ordered for capture?

Expected claims:

- Only abstained questions are read; normalization lowercases, strips a trailing question mark and collapses whitespace; groups sort by count then last asked, descending.

Evidence: `core/insights.py:L41-L41`, grade 2. This code directly supports the stated expected behavior.

```python
    return " ".join(q.lower().strip().rstrip("?").split())
```

Evidence: `core/insights.py:L51-L51`, grade 2. This code directly supports the stated expected behavior.

```python
    rows = QaQueryRepository(session, workspace_id).list_for_kb(kb_id, abstained_only=True)
```

Evidence: `core/insights.py:L59-L64`, grade 2. This code directly supports the stated expected behavior.

```python
            groups[key] = UnansweredQuestion(question=r.question, count=1, last_asked=r.created_at)
        else:
            g.count += 1
            if r.created_at > g.last_asked:
                g.last_asked = r.created_at
    return sorted(groups.values(), key=lambda g: (g.count, g.last_asked), reverse=True)
```

## kt-024 — lookup

Which uniqueness key prevents duplicate source documents and how is the corresponding repository lookup scoped?

Expected claims:

- Documents have a unique source_id/external_id index; get_by_external also filters workspace_id.

Evidence: `data/models.py:L156-L156`, grade 2. This code directly supports the stated expected behavior.

```python
        Index("ix_documents_source_external", "source_id", "external_id", unique=True),
```

Evidence: `data/repositories.py:L322-L329`, grade 2. This code directly supports the stated expected behavior.

```python
    def get_by_external(self, source_id: uuid.UUID, external_id: str) -> Document | None:
        stmt = select(Document).where(
            Document.workspace_id == self.workspace_id,
            Document.source_id == source_id,
            Document.external_id == external_id,
        )
        return self._session.scalars(stmt).first()

```
