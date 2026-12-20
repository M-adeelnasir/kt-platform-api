"""Official MCP/API reference candidates checked against original snapshot excerpts."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter

import httpx
from fastapi import FastAPI
from mcp import Client

from ai.reference_types import ReferenceSearchResult, ReferenceTarget
from ai.telemetry import collect_traces
from core.code_tools import ReadOnlyCodeTools, ToolBinding
from scripts.mcp_code_tools import build_server


async def exercise_references(
    app: FastAPI,
    binding: ToolBinding,
    target: ReferenceTarget,
    expected_path: str | None,
) -> dict[str, object]:
    started = perf_counter()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        backend = ReadOnlyCodeTools(binding, client=http)
        with collect_traces() as traces:
            direct = await backend.find_references(target)
            async with Client(build_server(backend)) as agent:
                result = await agent.call_tool(
                    "kt_find_references_v1",
                    {"target": target.model_dump(mode="json")},
                )
                if result.is_error:
                    raise ValueError("reference MCP tool returned an error")
                observed = ReferenceSearchResult.model_validate_json(
                    json.dumps(result.structured_content)
                )
            if direct != observed or observed.status != "ok" or not observed.matches:
                raise ValueError("API/MCP reference results differ or have no target evidence")
            expected = (
                [r for r in observed.matches if r.source.path == expected_path]
                if expected_path
                else [r for r in observed.matches if r.source.path != target.path]
            )
            if {r.kind for r in expected} != {"import", "load"}:
                raise ValueError("expected cross-file import and load were not found")
            for match in observed.matches:
                excerpt = await backend.get_source(match.chunk_id)
                a, b = match.source, excerpt.reference
                if (
                    not excerpt.is_current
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
                    or excerpt.text[a.start_char - b.start_char : a.end_char - b.start_char]
                    != match.spelling
                ):
                    raise ValueError("reference span does not match exact current source")
    return {
        "acceptance_check_passed": True,
        "sdk": f"mcp=={version('mcp')}",
        "server_version": "1.1.0",
        "result": observed.model_dump(mode="json"),
        "expected_reference_path": expected_path,
        "kind_counts": dict(Counter(r.kind for r in observed.matches)),
        "api_mcp_results_equal": True,
        "all_spans_match_current_source": True,
        "elapsed_ms": (perf_counter() - started) * 1000,
        "traces": [asdict(t) for t in traces],
        "transport": "official SDK in-memory MCP; actual FastAPI through ASGI transport",
        "limitations": [
            "one-hop import/name syntax only; no runtime binding resolution",
            "functional smoke, not independent recall labels or agent/load evaluation",
            "isolated storage; no production DB/vector writes or answer generation",
        ],
    }
