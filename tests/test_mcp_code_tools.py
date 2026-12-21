"""Official MCP protocol discovery/calls, plus bounded fixed-scope HTTP behavior."""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from ai.types import SymbolSearchResult
from core.code_tools import ReadOnlyCodeTools, ToolBinding, ToolFailure
from scripts.mcp_code_tools import build_server

mcp = pytest.importorskip("mcp")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.asyncio
async def test_official_protocol_discovery_structured_result_and_bound_scope() -> None:
    calls = []
    binding = ToolBinding(knowledge_base_id=uuid.UUID(int=7))

    async def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        assert request.method == "GET" and f"/{binding.knowledge_base_id}/" in request.url.path
        return httpx.Response(
            200,
            json=SymbolSearchResult(
                name="target", candidate_chunks_checked=0, matches=[]
            ).model_dump(),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        server = build_server(ReadOnlyCodeTools(binding, client=http))
        async with mcp.Client(server) as client:
            listed = await client.list_tools()
            assert {t.name for t in listed.tools} == {
                "kt_find_symbol_v1",
                "kt_get_source_v1",
                "kt_investigate_symbol_v1",
                "kt_find_references_v1",
                "kt_search_code_v1",
                "kt_search_developer_index_v1",
            }
            assert all(t.annotations and t.annotations.read_only_hint for t in listed.tools)
            result = await client.call_tool("kt_find_symbol_v1", {"name": "target"})
            assert not result.is_error and result.structured_content is not None
            assert result.structured_content["contract_version"] == "kt-code-tools-v1"
            assert result.structured_content["result"]["complete"] is False
            invalid = await client.call_tool("kt_find_symbol_v1", {"name": "bad()"})
            assert invalid.is_error and len(calls) == 1
            bad_search = await client.call_tool("kt_search_code_v1", {"search": {"query": "!!!"}})
            assert bad_search.is_error and len(calls) == 1
            # Unknown extra scope input cannot change the configured KB.
            await client.call_tool(
                "kt_find_symbol_v1", {"name": "target", "knowledge_base_id": str(uuid.UUID(int=99))}
            )
            assert all(f"/{binding.knowledge_base_id}/" in r.url.path for r in calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["status", "bytes", "schema", "wrong_name", "timeout", "redirect"])
async def test_http_errors_are_safe_bounded_and_do_not_follow_redirects(case: str) -> None:
    async def handle(request: httpx.Request) -> httpx.Response:
        if case == "status":
            return httpx.Response(503, text="PRIVATE source and credential")
        if case == "bytes":
            return httpx.Response(200, text="x" * 131073)
        if case == "schema":
            return httpx.Response(200, json={"name": "PRIVATE malformed"})
        if case == "timeout":
            await asyncio.sleep(1)
        if case == "redirect":
            return httpx.Response(302, headers={"Location": "https://unrelated.test"})
        return httpx.Response(
            200, json={"name": "wrong", "candidate_chunks_checked": 0, "matches": []}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        tools = ReadOnlyCodeTools(
            ToolBinding(knowledge_base_id=uuid.UUID(int=7)), client=http, timeout_seconds=0.01
        )
        with pytest.raises(ToolFailure) as failure:
            await tools.find_symbol("target")
        assert "PRIVATE" not in str(failure.value)
        assert failure.value.retryable == (case in {"status", "timeout"})


def test_binding_rejects_embedded_credentials_and_arbitrary_protocols() -> None:
    for url in ("file:///tmp/source", "https://user:password@server", "https://server?q=secret"):
        with pytest.raises(ValidationError):
            ToolBinding(base_url=url, knowledge_base_id=uuid.UUID(int=1))


@pytest.mark.asyncio
async def test_real_stdio_protocol_discovery_in_a_subprocess() -> None:
    params = mcp.StdioServerParameters(
        command=sys.executable,
        args=["-m", "scripts.mcp_code_tools", "--kb-id", str(uuid.UUID(int=1))],
        cwd=ROOT,
    )
    async with asyncio.timeout(15), mcp.Client(params) as client:
        listed = await client.list_tools()
        assert len(listed.tools) == 6
        assert all(t.output_schema is not None for t in listed.tools)


@pytest.mark.asyncio
async def test_mcp_cancellation_reaches_pending_backend_request() -> None:
    started, stopped = asyncio.Event(), asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.sleep(10)
            return httpx.Response(200)
        finally:
            stopped.set()

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        server = build_server(
            ReadOnlyCodeTools(ToolBinding(knowledge_base_id=uuid.UUID(int=1)), client=http)
        )
        async with mcp.Client(server) as client:
            task = asyncio.create_task(client.call_tool("kt_find_symbol_v1", {"name": "target"}))
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await asyncio.wait_for(stopped.wait(), timeout=2)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["scope", "status"])
async def test_reference_client_rejects_wrong_scope_or_invalid_status(failure: str) -> None:
    from ai.reference_types import ReferenceTarget

    target = ReferenceTarget(name="work", path="pkg/target.py", source_id=uuid.UUID(int=1))

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path.endswith("/references")
        assert request.url.params["source_id"] == str(target.source_id)
        other = target.model_copy(update={"source_id": uuid.UUID(int=2)})
        return httpx.Response(
            200,
            json={
                "target": (other if failure == "scope" else target).model_dump(mode="json"),
                "status": "target_not_found" if failure == "scope" else "ok",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        tools = ReadOnlyCodeTools(ToolBinding(knowledge_base_id=uuid.UUID(int=7)), client=http)
        with pytest.raises(ToolFailure, match="invalid_response"):
            await tools.find_references(target)


@pytest.mark.asyncio
async def test_search_client_rejects_a_different_echoed_query() -> None:
    from ai.code_search_types import CodeSearchRequest

    async def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path.endswith("/code-search")
        assert request.url.params["query"] == "needle"
        return httpx.Response(
            200,
            json={
                "request": {"query": "other"},
                "candidate_chunks_checked": 0,
                "ranked_matches": 0,
                "has_more": False,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        tools = ReadOnlyCodeTools(ToolBinding(knowledge_base_id=uuid.UUID(int=1)), client=http)
        with pytest.raises(ToolFailure, match="invalid_response"):
            await tools.search_code(CodeSearchRequest(query="needle"))
