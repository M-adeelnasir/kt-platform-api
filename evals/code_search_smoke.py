"""Functional SDK/API code search against already-published isolated repository evidence."""

from __future__ import annotations

import json
from dataclasses import asdict
from time import perf_counter

import httpx
from fastapi import FastAPI
from mcp import Client

from ai.code_search_types import CodeSearchRequest, CodeSearchResult
from ai.telemetry import collect_traces
from core.code_tools import ReadOnlyCodeTools, ToolBinding
from scripts.mcp_code_tools import build_server


async def exercise_code_search(
    app: FastAPI,
    binding: ToolBinding,
    search: CodeSearchRequest,
) -> dict[str, object]:
    started = perf_counter()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        tools = ReadOnlyCodeTools(binding, client=http)
        with collect_traces() as traces:
            direct = await tools.search_code(search)
            async with Client(build_server(tools)) as agent:
                result = await agent.call_tool(
                    "kt_search_code_v1", {"search": search.model_dump(mode="json")}
                )
                if result.is_error:
                    raise ValueError("code search MCP tool returned an error")
                observed = CodeSearchResult.model_validate_json(
                    json.dumps(result.structured_content)
                )
            if direct != observed or not observed.matches:
                raise ValueError("code search API/MCP results differ or have no evidence")
            for hit in observed.matches:
                original = await tools.get_source(hit.chunk_id)
                a, b = hit.source, original.reference
                if (
                    not original.is_current
                    or any(
                        getattr(a, k) != getattr(b, k)
                        for k in (
                            "repository_key",
                            "commit",
                            "blob",
                            "path",
                            "content_sha256",
                            "chunking_policy",
                        )
                    )
                    or not b.start_char <= a.start_char < a.end_char <= b.end_char
                    or original.text[a.start_char - b.start_char : a.end_char - b.start_char]
                    != hit.text
                ):
                    raise ValueError("code search excerpt differs from exact current source")
            if search.path is None:
                raise ValueError("smoke requires an exact path to exercise both path filters")
            prefix = search.path.rsplit("/", 1)[0]
            narrowed = await tools.search_code(
                CodeSearchRequest(
                    query=search.query,
                    source_id=search.source_id,
                    path_prefix=prefix,
                    top_k=search.top_k,
                )
            )
            missing = await tools.search_code(
                CodeSearchRequest(
                    query=search.query,
                    source_id=search.source_id,
                    path="__missing__/source.py",
                )
            )
            if not narrowed.matches or missing.matches:
                raise ValueError("path-filter smoke did not behave as expected")
    return {
        "acceptance_check_passed": True,
        "server_version": "1.2.0",
        "api_mcp_results_equal": True,
        "all_excerpts_match_current_source": True,
        "result": observed.model_dump(mode="json"),
        "directory_filtered": narrowed.model_dump(mode="json"),
        "missing_path": missing.model_dump(mode="json"),
        "elapsed_ms": (perf_counter() - started) * 1000,
        "traces": [asdict(t) for t in traces],
        "transport": "official SDK in-memory MCP; actual FastAPI through ASGI transport",
        "limitations": [
            "BM25-only current indexed Python, not symbol or semantic resolution",
            "functional smoke on a small allowlist, not recall/agent/load evaluation",
            "no answer generation or production DB/vector writes",
        ],
    }
