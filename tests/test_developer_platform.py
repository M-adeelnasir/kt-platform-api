"""Persistent publication/search, pagination, cancellation, history, and protocol parity."""

from __future__ import annotations

import httpx
import pytest
from sqlalchemy import select

from ai.developer_search_types import DeveloperSearchPage, DeveloperSearchRequest
from ai.rag import answer_question
from ai.types import GroundedAnswer
from core.answer_history import answer_history
from core.code_tools import ReadOnlyCodeTools, ToolBinding
from core.developer_search import DiscoveryCancelled, SearchCursorError, search_developer_index
from core.provenance import ProvenanceError
from data.models import DeveloperIndex, KnowledgeBase, QaQuery
from tests.test_repository_publication import (
    Environment,
    FaultStore,
    client,
    environment,
    manifest,
    publish,
)

__all__ = ["environment"]


def test_history_cursor_uses_database_timestamp_order_across_dates(
    environment: Environment,
) -> None:
    from datetime import UTC, datetime

    env = environment
    rows = [
        QaQuery(
            workspace_id=env.workspace.id,
            knowledge_base_id=env.kb.id,
            question=f"day {i}",
            abstained=True,
            created_at=datetime(2026, 12, i, tzinfo=UTC),
        )
        for i in (1, 2, 3)
    ]
    env.session.add_all(rows)
    env.session.commit()
    first = answer_history(env.session, workspace_id=env.workspace.id, kb_id=env.kb.id, limit=1)
    assert first.items[0].question == "day 3"
    second = answer_history(
        env.session,
        workspace_id=env.workspace.id,
        kb_id=env.kb.id,
        limit=1,
        before=first.next_cursor,
    )
    assert second.items[0].question == "day 2"


def test_persistent_search_exceeds_legacy_request_rebuild_limits(environment: Environment) -> None:
    from core.repository_snapshot import (
        CaptureLimits,
        SnapshotFile,
        SnapshotManifest,
        blob_hash,
        text_hash,
    )

    env = environment
    snapshot = SnapshotManifest(
        repository_key="test",
        commit="a" * 40,
        tree="d" * 40,
        include=("src",),
        limits=CaptureLimits(max_files=512),
        files=tuple(
            SnapshotFile(
                path=f"src/file_{i:03d}.py",
                text=f"needle = {i}\n",
                blob=blob_hash(f"needle = {i}\n"),
                sha256=text_hash(f"needle = {i}\n"),
            )
            for i in range(300)
        ),
    )
    publish(env, snapshot, FaultStore())
    result = search(env, top_k=10)
    assert result.candidate_chunks_checked == result.ranked_matches == 300
    assert len(result.matches) == 10 and result.next_cursor is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [True, False])
async def test_http_cancellation_waits_for_search_worker_before_returning(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
    disconnect: bool,
) -> None:
    import asyncio
    import threading
    import time
    from collections.abc import Callable
    from typing import Never, cast
    from unittest.mock import AsyncMock

    from fastapi import HTTPException, Request

    from app.deps import RequestContext
    from app.routers.knowledge import lookup_developer_index

    started, stopped = threading.Event(), threading.Event()

    def work(_session: object, *, cancelled: Callable[[], bool], **kwargs: object) -> Never:
        started.set()
        try:
            deadline = time.monotonic() + 3
            while not cancelled():
                assert time.monotonic() < deadline
                time.sleep(0.005)
            raise DiscoveryCancelled()
        finally:
            stopped.set()

    monkeypatch.setattr("app.routers.knowledge.search_developer_index", work)
    fake = AsyncMock(spec=Request)
    fake.is_disconnected.return_value = disconnect
    env = environment
    task = asyncio.create_task(
        lookup_developer_index(
            env.kb.id,
            cast(Request, fake),
            DeveloperSearchRequest(query="x"),
            RequestContext(env.workspace, env.member),
            env.session,
        )
    )
    if disconnect:
        with pytest.raises(HTTPException) as error:
            await task
        assert error.value.status_code == 499
    else:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stopped.is_set()


def test_reexport_references_are_explicit_candidates_and_opt_in(environment: Environment) -> None:
    from ai.reference_types import ReferenceTarget
    from core.code_references import find_references

    env = environment
    publish(
        env,
        manifest(
            "a",
            {
                "src/pkg/impl.py": "def work(): return 1\n",
                "src/pkg/api.py": "from .impl import work as public\n",
                "src/pkg/__init__.py": "from .api import public as run\n",
                "src/client.py": "from pkg import run\nrun()\n",
            },
        ),
        FaultStore(),
    )
    target = ReferenceTarget(
        name="work", path="src/pkg/impl.py", source_id=env.source.id, module_root="src"
    )
    direct = find_references(
        env.session, workspace_id=env.workspace.id, knowledge_base_id=env.kb.id, target=target
    )
    assert not any(m.source.path == "src/client.py" for m in direct.matches)
    followed = find_references(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        target=target.model_copy(update={"follow_reexports": True}),
    )
    loads = [m for m in followed.matches if m.source.path == "src/client.py" and m.kind == "load"]
    assert len(loads) == 1 and loads[0].reason == "reexport_associated_load"
    assert loads[0].via_modules == ["pkg.impl", "pkg.api"]
    assert loads[0].association == "candidate_only"


def test_backfill_is_scoped_idempotent_and_does_not_embed(environment: Environment) -> None:
    from sqlalchemy import delete

    from core.developer_index import rebuild_current_index

    env = environment
    publish(env, manifest("a"), FaultStore())
    env.session.execute(delete(DeveloperIndex))
    env.session.commit()
    result = rebuild_current_index(
        env.session, workspace_id=env.workspace.id, kb_id=env.kb.id, source_id=env.source.id
    )
    env.session.commit()
    again = rebuild_current_index(
        env.session, workspace_id=env.workspace.id, kb_id=env.kb.id, source_id=env.source.id
    )
    assert result == again
    with pytest.raises(Exception, match="source not found"):
        rebuild_current_index(
            env.session,
            workspace_id=env.workspace.id,
            kb_id=env.other_kb.id,
            source_id=env.source.id,
        )


def search(env: Environment, **kwargs: object) -> DeveloperSearchPage:
    return search_developer_index(
        env.session,
        workspace_id=env.workspace.id,
        knowledge_base_id=env.kb.id,
        search=DeveloperSearchRequest.model_validate({"query": "needle", **kwargs}),
    )


def test_persistent_index_survives_reload_and_pages_without_rebuilding(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = environment
    publish(
        env,
        manifest("a", {"src/a.py": "def needle(): return 1\n", "src/b.py": "needle = 2\n"}),
        FaultStore(),
    )
    env.session.expunge_all()
    monkeypatch.setattr(
        "core.developer_index.PythonSourceIndex", lambda *a: pytest.fail("reparsed on read")
    )
    first = search(env, top_k=1)
    assert first.next_cursor is not None and first.offset == 0
    second = search(env, top_k=1, cursor=first.next_cursor)
    assert second.offset == 1 and second.next_cursor is None
    assert first.matches[0].chunk_id != second.matches[0].chunk_id
    assert first.ranked_matches == second.ranked_matches == 2
    assert env.session.scalar(select(DeveloperIndex)) is not None


def test_exact_persistent_symbols_and_multilanguage_text(environment: Environment) -> None:
    env = environment
    publish(
        env,
        manifest("a", {"src/a.py": "def needle(): return 1\n", "src/readme.md": "needle docs\n"}),
        FaultStore(),
    )
    result = search(env, kind="symbol")
    assert len(result.matches) == 1 and result.matches[0].definitions[0].symbol == "needle"
    assert search(env).candidate_chunks_checked == 1
    assert search(env, language="all").candidate_chunks_checked == 2
    assert (
        search(env, language="all", path="src/readme.md").matches[0].source.path == "src/readme.md"
    )


@pytest.mark.parametrize("change", ["query", "path", "top_k", "source", "revision", "malformed"])
def test_cursors_refuse_query_scope_and_revision_changes(
    environment: Environment, change: str
) -> None:
    env = environment
    files = {"src/a.py": "needle = 1\n", "src/b.py": "needle = 2\n"}
    store = FaultStore()
    publish(env, manifest("a", files), store)
    first = search(env, top_k=1)
    assert first.next_cursor is not None
    options: dict[str, object] = {"top_k": 1, "cursor": first.next_cursor}
    if change == "query":
        options["query"] = "other"
    elif change == "path":
        options["path_prefix"] = "src"
    elif change == "top_k":
        options["top_k"] = 2
    elif change == "source":
        options["source_id"] = env.source.id
    elif change == "revision":
        publish(env, manifest("b", files), store)
    elif change == "malformed":
        options["cursor"] = "bad!"
    with pytest.raises(SearchCursorError):
        search(env, **options)


def test_persistent_artifact_corruption_and_cancellation_fail_explicitly(
    environment: Environment,
) -> None:
    env = environment
    publish(env, manifest("a"), FaultStore())
    with pytest.raises(DiscoveryCancelled):
        search_developer_index(
            env.session,
            workspace_id=env.workspace.id,
            knowledge_base_id=env.kb.id,
            search=DeveloperSearchRequest(query="x"),
            cancelled=lambda: True,
        )
    artifact = env.session.scalar(select(DeveloperIndex))
    assert artifact is not None
    artifact.payload_sha256 = "f" * 64
    env.session.commit()
    with pytest.raises(ProvenanceError):
        search(env)


def test_answer_assessments_are_durable_scoped_paged_and_revision_aware(
    environment: Environment,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = environment
    monkeypatch.setattr("ai.rag.retrieve", lambda *a, **k: [])
    monkeypatch.setattr(
        "ai.rag.generate_grounded_answer",
        lambda *a, **k: GroundedAnswer(answer="Unknown", abstained=True),
    )
    for question in ("one", "two", "three"):
        result = answer_question(
            env.session, workspace=env.workspace, knowledge_base_id=env.kb.id, question=question
        )
        assert result.query_id is not None
    first = answer_history(env.session, workspace_id=env.workspace.id, kb_id=env.kb.id, limit=2)
    assert len(first.items) == 2 and first.next_cursor is not None
    assert first.items[0].assessment is not None and first.items[0].is_current is True
    second = answer_history(
        env.session,
        workspace_id=env.workspace.id,
        kb_id=env.kb.id,
        before=first.next_cursor,
        limit=2,
    )
    assert len(second.items) == 1 and second.next_cursor is None
    assert not {x.query_id for x in first.items}.intersection(x.query_id for x in second.items)
    with pytest.raises(LookupError):
        answer_history(
            env.session,
            workspace_id=env.workspace.id,
            kb_id=env.other_kb.id,
            before=first.next_cursor,
        )
    kb = env.session.get(KnowledgeBase, env.kb.id)
    assert kb is not None
    kb.content_revision += 1
    env.session.commit()
    assert (
        answer_history(env.session, workspace_id=env.workspace.id, kb_id=env.kb.id)
        .items[0]
        .is_current
        is False
    )
    env.session.add(
        QaQuery(
            workspace_id=env.workspace.id,
            knowledge_base_id=env.kb.id,
            question="legacy",
            abstained=True,
        )
    )
    env.session.commit()
    legacy = next(
        i
        for i in answer_history(env.session, workspace_id=env.workspace.id, kb_id=env.kb.id).items
        if i.question == "legacy"
    )
    assert legacy.assessment is None and legacy.is_current is None


@pytest.mark.asyncio
async def test_index_api_client_and_mcp_share_pages(environment: Environment) -> None:
    import mcp

    from scripts.mcp_code_tools import build_server

    env = environment
    publish(
        env, manifest("a", {"src/a.py": "needle = 1\n", "src/b.py": "needle = 2\n"}), FaultStore()
    )
    api = client(env)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api.app), base_url="http://test"
    ) as http:
        tools = ReadOnlyCodeTools(
            ToolBinding(base_url="http://test", knowledge_base_id=env.kb.id), client=http
        )
        first = await tools.search_developer_index(DeveloperSearchRequest(query="needle", top_k=1))
        assert first.next_cursor is not None
        async with mcp.Client(build_server(tools)) as protocol:
            result = await protocol.call_tool(
                "kt_search_developer_index_v1",
                {
                    "search": {
                        "query": "needle",
                        "top_k": 1,
                        "cursor": first.next_cursor,
                    }
                },
            )
            assert not result.is_error and result.structured_content is not None
            assert result.structured_content["offset"] == 1
    assert (
        api.get(
            f"/knowledge-bases/{env.kb.id}/developer-search", params={"query": "!!!"}
        ).status_code
        == 422
    )
    assert (
        api.get(
            f"/knowledge-bases/{env.kb.id}/developer-search",
            params={"query": "needle", "cursor": "bad"},
        ).status_code
        == 409
    )
