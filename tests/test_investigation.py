"""Bounded workflow semantics: retry, cancellation, checkpoint revalidation and exact evidence."""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

import pytest

from ai.source_facts import PythonSourceIndex
from ai.types import SourceExcerpt, SourceReference, SymbolSearchResult
from core.code_tools import ToolBinding, ToolFailure
from core.investigation import (
    InvestigationState,
    InvestigationTarget,
    investigate,
    load_checkpoint,
    save_checkpoint,
)
from core.repository_snapshot import blob_hash, text_hash


class Tools:
    def __init__(self, *, commit: str = "a" * 40) -> None:
        self.binding = ToolBinding(knowledge_base_id=uuid.UUID(int=1))
        self.text = "def target(n=5):\n    return n\n"
        chunk_id = str(uuid.UUID(int=2))
        ref = SourceReference(
            repository_key="test",
            commit=commit,
            blob=blob_hash(self.text),
            path="src/a.py",
            content_sha256=text_hash(self.text),
            start_char=0,
            end_char=len(self.text),
            start_line=1,
            end_line=2,
        )
        self.fact = PythonSourceIndex(self.text).facts_for(chunk_id, ref, definitions_only=True)[0]
        self.source = SourceExcerpt(
            chunk_id=chunk_id,
            document_id=str(uuid.UUID(int=3)),
            reference=ref,
            text=self.text,
            is_current=True,
        )
        self.found = SymbolSearchResult(
            name="target", candidate_chunks_checked=1, matches=[self.fact]
        )
        self.calls: list[str] = []
        self.fail_find = 0
        self.permanent = False
        self.started: asyncio.Event | None = None
        self.block_source = False

    async def find_symbol(
        self, name: str, path: str | None = None, source_id: uuid.UUID | None = None
    ) -> SymbolSearchResult:
        self.calls.append("find")
        if self.permanent:
            raise ToolFailure("forbidden")
        if self.fail_find:
            self.fail_find -= 1
            raise ToolFailure("unavailable", retryable=True)
        return self.found

    async def get_source(self, chunk_id: uuid.UUID) -> SourceExcerpt:
        self.calls.append("source")
        if self.started is not None:
            self.started.set()
        if self.block_source:
            await asyncio.sleep(10)
        return self.source


def state(
    tools: Tools,
    *,
    max_calls: int = 6,
    deadline_seconds: float = 30,
) -> InvestigationState:
    return InvestigationState(
        binding=tools.binding,
        target=InvestigationTarget(name="target"),
        max_calls=max_calls,
        deadline_seconds=deadline_seconds,
    )


@pytest.mark.asyncio
async def test_two_step_success_and_one_transient_retry() -> None:
    tools = Tools()
    result = await investigate(state(tools), tools)
    assert result.status == "complete" and result.calls_used == 2
    assert result.evidence == tools.source and result.complete_search is False
    tools = Tools()
    tools.fail_find = 1
    result = await investigate(state(tools), tools)
    assert result.status == "complete" and result.calls_used == 3
    assert [a.status for a in result.attempts] == ["error", "ok", "ok"]


@pytest.mark.asyncio
async def test_permanent_error_and_lifetime_call_budget_do_not_loop() -> None:
    tools = Tools()
    tools.permanent = True
    result = await investigate(state(tools), tools)
    assert result.status == "blocked" and result.calls_used == 1
    tools = Tools()
    tools.fail_find = 1
    result = await investigate(state(tools, max_calls=2), tools)
    assert result.status == "budget_exhausted" and result.calls_used == 2
    assert tools.calls == ["find", "find"] and result.evidence is None


@pytest.mark.asyncio
async def test_ambiguity_and_missing_result_are_explicit_incomplete_outcomes() -> None:
    for matches, expected in [([], "not_found"), ([Tools().fact] * 2, "ambiguous")]:
        tools = Tools()
        tools.found.matches = matches
        result = await investigate(state(tools), tools)
        assert result.status == expected and tools.calls == ["find"]
        assert result.complete_search is False


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["stale", "revision", "path", "length", "lines"])
async def test_evidence_identity_and_span_mismatches_withhold_completion(mutation: str) -> None:
    tools = Tools()
    if mutation == "stale":
        tools.source.is_current = False
    elif mutation == "length":
        tools.source.text += "extra"
    else:
        update = (
            {"commit": "b" * 40}
            if mutation == "revision"
            else ({"path": "src/b.py"} if mutation == "path" else {"start_line": 2})
        )
        tools.source.reference = tools.source.reference.model_copy(update=update)
    result = await investigate(state(tools), tools)
    assert result.status == "blocked" and result.evidence is None


@pytest.mark.asyncio
async def test_deadline_and_cancellation_stop_work_and_resume_revalidates(tmp_path: Path) -> None:
    tools = Tools()
    tools.block_source = True
    result = await investigate(state(tools, deadline_seconds=0.01), tools)
    assert result.status == "blocked" and result.error_code == "deadline"
    assert result.attempts[-1].status == "cancelled"
    tools.started = asyncio.Event()
    pending = state(tools)
    task = asyncio.create_task(investigate(pending, tools))
    await asyncio.wait_for(tools.started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pending.status == "cancelled" and pending.evidence is None
    checkpoint = tmp_path / "investigation.json"
    save_checkpoint(checkpoint, pending)
    loaded = load_checkpoint(checkpoint)
    newer = Tools(commit="b" * 40)
    resumed = await investigate(loaded, newer)
    assert newer.calls == ["find", "source"]
    assert resumed.status == "complete" and resumed.calls_used == 4
    assert resumed.evidence is not None and resumed.evidence.reference.commit == "b" * 40


@pytest.mark.asyncio
async def test_cancel_before_first_call_and_binding_mismatch() -> None:
    tools = Tools()
    event = asyncio.Event()
    event.set()
    pending = state(tools)
    with pytest.raises(asyncio.CancelledError):
        await investigate(pending, tools, cancel=event)
    assert pending.calls_used == 0 and not tools.calls
    wrong = state(tools)
    wrong.binding = ToolBinding(knowledge_base_id=uuid.UUID(int=99))
    with pytest.raises(ValueError, match="binding"):
        await investigate(wrong, tools)


def test_checkpoint_byte_budget_and_no_partial_tmp_file(tmp_path: Path) -> None:
    path = tmp_path / "large.json"
    path.write_bytes(b"x" * 131073)
    with pytest.raises(ValueError, match="byte budget"):
        load_checkpoint(path)
    path = tmp_path / "normal.json"
    original = state(Tools())
    save_checkpoint(path, original)
    assert load_checkpoint(path) == original
    assert not path.with_name(path.name + ".tmp").exists()


def test_cli_new_and_resume_refetch_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts import investigate_symbol

    tools = Tools()
    monkeypatch.setattr(investigate_symbol, "ReadOnlyCodeTools", lambda binding: tools)
    path = tmp_path / "case.json"
    argv = ["investigate", "--kb-id", str(tools.binding.knowledge_base_id), "--state", str(path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--name", "target"])
    assert investigate_symbol.main() == 0
    assert load_checkpoint(path).calls_used == 2
    capsys.readouterr()
    tools.source.is_current = False
    monkeypatch.setattr(sys, "argv", [*argv, "--resume"])
    assert investigate_symbol.main() == 1
    resumed = load_checkpoint(path)
    assert resumed.calls_used == 4 and resumed.status == "blocked"
    assert resumed.evidence is None
    assert tools.calls == ["find", "source", "find", "source"]


def test_cli_never_overwrites_existing_checkpoint_as_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import investigate_symbol

    path = tmp_path / "existing.json"
    path.write_text("keep this checkpoint", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "investigate",
            "--kb-id",
            str(uuid.UUID(int=1)),
            "--state",
            str(path),
            "--name",
            "target",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        investigate_symbol.main()
    assert exc.value.code == 2
    assert path.read_text(encoding="utf-8") == "keep this checkpoint"
