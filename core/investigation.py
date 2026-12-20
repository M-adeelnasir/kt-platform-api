"""A deterministic, resumable positive-definition investigation; no generated plan/code."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import perf_counter
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai.telemetry import async_traced
from ai.types import SourceExcerpt, SourceFact
from core.code_discovery import SYMBOL_PATTERN
from core.code_tools import CodeTools, ToolBinding, ToolFailure

T = TypeVar("T")


class InvestigationTarget(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    name: str = Field(min_length=1, max_length=128, pattern=f"^(?:{SYMBOL_PATTERN})$")
    path: str | None = Field(default=None, max_length=384)
    source_id: uuid.UUID | None = None


class ToolAttempt(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step: Literal["find_symbol", "get_source"]
    status: Literal["running", "ok", "error", "cancelled"] = "running"
    error_code: str | None = None
    elapsed_ms: float = Field(default=0, ge=0)


class InvestigationState(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)
    contract_version: Literal["kt-investigation-v1"] = "kt-investigation-v1"
    investigation_id: uuid.UUID = Field(default_factory=uuid.uuid4)
    binding: ToolBinding
    target: InvestigationTarget
    max_calls: int = Field(default=6, ge=2, le=12, strict=True)
    deadline_seconds: float = Field(default=30, gt=0, le=120, allow_inf_nan=False)
    calls_used: int = Field(default=0, ge=0, le=12, strict=True)
    attempts: list[ToolAttempt] = Field(default_factory=list, max_length=12)
    status: Literal[
        "new",
        "running",
        "complete",
        "not_found",
        "ambiguous",
        "blocked",
        "budget_exhausted",
        "cancelled",
    ] = "new"
    error_code: str | None = None
    complete_search: Literal[False] = False
    matches: list[SourceFact] = Field(default_factory=list, max_length=32)
    evidence: SourceExcerpt | None = None

    @model_validator(mode="after")
    def check_budget(self) -> InvestigationState:
        if self.calls_used > self.max_calls or len(self.attempts) > self.calls_used:
            raise ValueError("invalid investigation call ledger")
        return self


def _check_evidence(fact: SourceFact, excerpt: SourceExcerpt) -> None:
    a, b = fact.source, excerpt.reference
    if (
        not excerpt.is_current
        or excerpt.chunk_id != fact.chunk_id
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
        or len(excerpt.text) != b.end_char - b.start_char
    ):
        raise ToolFailure("stale_or_mismatched_evidence")
    lo, hi = a.start_char - b.start_char, a.end_char - b.start_char
    if (
        not excerpt.text[lo:hi].strip()
        or b.start_line + excerpt.text.count("\n", 0, lo) != a.start_line
        or b.start_line + excerpt.text.count("\n", 0, hi - 1) != a.end_line
        or len(excerpt.text.encode("utf-8")) > 32768
    ):
        raise ToolFailure("invalid_source_span")


@async_traced("symbol_investigation")
async def investigate(
    state: InvestigationState,
    tools: CodeTools,
    *,
    cancel: asyncio.Event | None = None,
) -> InvestigationState:
    if state.binding != tools.binding:
        raise ValueError("checkpoint binding differs from configured tool scope")
    # Checkpoints are untrusted resume hints: rediscover/refetch instead of trusting saved proof.
    state.matches, state.evidence = [], None
    state.status, state.error_code = "running", None

    async def call(
        step: Literal["find_symbol", "get_source"], action: Callable[[], Awaitable[T]]
    ) -> T:
        for retry in range(2):
            if cancel is not None and cancel.is_set():
                raise asyncio.CancelledError
            if state.calls_used >= state.max_calls:
                state.status = "budget_exhausted"
                raise ToolFailure("call_budget")
            state.calls_used += 1
            attempt = ToolAttempt(step=step)
            state.attempts.append(attempt)
            started = perf_counter()
            try:
                result = await action()
                attempt.status = "ok"
                return result
            except ToolFailure as exc:
                attempt.status, attempt.error_code = "error", exc.code
                if not exc.retryable or retry == 1:
                    raise
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                attempt.status = "cancelled"
                raise
            finally:
                attempt.elapsed_ms = (perf_counter() - started) * 1000
        raise AssertionError("unreachable retry plan")

    try:
        async with asyncio.timeout(state.deadline_seconds):
            found = await call(
                "find_symbol",
                lambda: tools.find_symbol(
                    state.target.name,
                    state.target.path,
                    state.target.source_id,
                ),
            )
            state.matches = found.matches
            if not state.matches:
                state.status = "not_found"
            elif len(state.matches) != 1:
                state.status = "ambiguous"
            else:
                fact = state.matches[0]
                source = await call(
                    "get_source", lambda: tools.get_source(uuid.UUID(fact.chunk_id))
                )
                _check_evidence(fact, source)
                state.evidence, state.status = source, "complete"
    except ToolFailure as exc:
        state.status = "budget_exhausted" if exc.code == "call_budget" else "blocked"
        state.error_code = exc.code
        state.evidence = None
    except TimeoutError:
        state.status, state.error_code, state.evidence = "blocked", "deadline", None
    except asyncio.CancelledError:
        state.status, state.error_code, state.evidence = "cancelled", "cancelled", None
        raise
    return state


def save_checkpoint(path: Path, state: InvestigationState) -> None:
    data = state.model_dump_json(indent=2).encode("utf-8")
    if len(data) > 131072:
        raise ValueError("investigation checkpoint byte budget exceeded")
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> InvestigationState:
    with path.open("rb") as stream:
        data = stream.read(131073)
    if len(data) > 131072:
        raise ValueError("investigation checkpoint byte budget exceeded")
    return InvestigationState.model_validate_json(data)
