"""Nested/parallel/failing operation traces must remain correlated and request-local."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from ai.telemetry import collect_traces, count, stage, traced


@traced("child")
def child() -> None:
    with stage("work"):
        count("items", 2)


@traced("parent")
def parent(fail: bool = False) -> None:
    child()
    if fail:
        raise ValueError("a private message that must not be recorded")


def test_nested_traces_count_and_failure_cleanup() -> None:
    with collect_traces() as records:
        with pytest.raises(ValueError):
            parent(fail=True)
        parent()
    first_child, first_parent, second_child, second_parent = records
    assert first_child.parent_trace_id == first_parent.trace_id
    assert second_child.parent_trace_id == second_parent.trace_id
    assert second_parent.parent_trace_id is None
    assert first_parent.status == "error" and first_parent.error_type == "ValueError"
    assert second_parent.status == "ok"
    assert first_child.counts == {"items": 2} and first_child.stages_ms["work"] >= 0
    assert first_parent.total_ms >= first_child.total_ms


def test_threads_do_not_share_collectors_or_active_parent_ids() -> None:
    def run() -> tuple[str | None, str]:
        with collect_traces() as records:
            parent()
        return records[0].parent_trace_id, records[1].trace_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda _: run(), range(2)))
    assert all(child_parent == parent_id for child_parent, parent_id in rows)
    assert rows[0][1] != rows[1][1]
