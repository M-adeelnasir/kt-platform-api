"""Official SDK -> versioned MCP tools -> actual isolated FastAPI source evidence."""

from __future__ import annotations

import asyncio
import json
import tempfile
import uuid
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import httpx
from fastapi import FastAPI
from mcp import Client

from ai.telemetry import collect_traces
from ai.types import SourceExcerpt, SymbolSearchResult
from core.code_tools import ReadOnlyCodeTools, ToolBinding, ToolFailure
from core.investigation import (
    InvestigationState,
    InvestigationTarget,
    investigate,
    load_checkpoint,
    save_checkpoint,
)
from scripts.mcp_code_tools import build_server


async def exercise_mcp(app: FastAPI, binding: ToolBinding, symbol: str) -> dict[str, object]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
        backend = ReadOnlyCodeTools(binding, client=http)
        started = perf_counter()
        found = await backend.find_symbol(symbol)
        if len(found.matches) != 1:
            raise ValueError("MCP smoke requires one unambiguous definition")
        source = await backend.get_source(uuid.UUID(found.matches[0].chunk_id))
        baseline_ms = (perf_counter() - started) * 1000
        with collect_traces() as traces:
            async with Client(build_server(backend)) as agent:
                listed = await agent.list_tools()
                symbols = await agent.call_tool("kt_find_symbol_v1", {"name": symbol})
                evidence = await agent.call_tool("kt_get_source_v1", {"chunk_id": source.chunk_id})
                started = perf_counter()
                result = await agent.call_tool(
                    "kt_investigate_symbol_v1", {"target": {"name": symbol}}
                )
                elapsed = (perf_counter() - started) * 1000
                if symbols.is_error or evidence.is_error or result.is_error:
                    raise ValueError("MCP tool returned a protocol/tool error")
                state = InvestigationState.model_validate_json(
                    json.dumps(result.structured_content)
                )
                if state.status != "complete" or state.evidence != source or state.calls_used != 2:
                    raise ValueError("MCP investigation did not resolve exact source")
        with tempfile.TemporaryDirectory(prefix="kt-investigation-") as temporary:
            checkpoint = Path(temporary) / "state.json"
            await asyncio.to_thread(save_checkpoint, checkpoint, state)
            resumed = await asyncio.to_thread(load_checkpoint, checkpoint)
            await investigate(resumed, backend)
        if resumed.status != "complete" or resumed.calls_used != 4 or resumed.evidence != source:
            raise ValueError("checkpoint resume did not revalidate source")

        class Flaky:
            def __init__(self) -> None:
                self.binding = binding
                self.first = True

            async def find_symbol(
                self, name: str, path: str | None = None, source_id: uuid.UUID | None = None
            ) -> SymbolSearchResult:
                if self.first:
                    self.first = False
                    raise ToolFailure("unavailable", retryable=True)
                return await backend.find_symbol(name, path, source_id)

            async def get_source(self, chunk_id: uuid.UUID) -> SourceExcerpt:
                return await backend.get_source(chunk_id)

        retried = await investigate(
            InvestigationState(binding=binding, target=InvestigationTarget(name=symbol)), Flaky()
        )
        if retried.status != "complete" or retried.calls_used != 3:
            raise ValueError("bounded retry scenario did not finish in three calls")
        return {
            "sdk": f"mcp=={version('mcp')}",
            "server_version": "1.0.0",
            "tool_contract": "kt-code-tools-v1",
            "workflow_contract": "kt-investigation-v1",
            "tool_names": [t.name for t in listed.tools],
            "tool_annotations": {
                t.name: t.annotations.model_dump() if t.annotations else None for t in listed.tools
            },
            "symbol_result": symbols.structured_content,
            "source_result": evidence.structured_content,
            "investigation": state.model_dump(),
            "resumed": resumed.model_dump(),
            "transient_retry": retried.model_dump(),
            "traces": [asdict(t) for t in traces],
            "baseline_direct_two_read_ms": baseline_ms,
            "mcp_investigation_ms": elapsed,
            "acceptance_check_passed": True,
            "transport": "official SDK in-memory MCP; actual FastAPI via ASGI transport",
            "limitations": [
                "deterministic client demo, not an LLM/IDE agent evaluation",
                "one symbol and isolated storage; no production DB/vector writes",
                "transient failure deliberately injected; resume re-fetches evidence",
            ],
        }
