"""Request-local timings and counters without source text, queries, or credentials."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from functools import wraps
from time import perf_counter
from typing import Any, ParamSpec, TypeVar

logger = logging.getLogger(__name__)
P = ParamSpec("P")
T = TypeVar("T")


@dataclass
class OperationTrace:
    operation: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    parent_trace_id: str | None = None
    status: str = "ok"
    error_type: str | None = None
    failed_stage: str | None = None
    total_ms: float = 0
    stages_ms: dict[str, float] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)


_active: ContextVar[OperationTrace | None] = ContextVar("pipeline_trace", default=None)
_collector: ContextVar[list[OperationTrace] | None] = ContextVar("trace_collector", default=None)


@contextmanager
def collect_traces() -> Iterator[list[OperationTrace]]:
    """Explicit in-process collection for tests and isolated measurements."""
    records: list[OperationTrace] = []
    token = _collector.set(records)
    try:
        yield records
    finally:
        _collector.reset(token)


@contextmanager
def stage(name: str) -> Iterator[None]:
    trace = _active.get()
    started = perf_counter()
    try:
        yield
    except BaseException:
        if trace is not None and trace.failed_stage is None:
            trace.failed_stage = name
        raise
    finally:
        if trace is not None:
            trace.stages_ms[name] = trace.stages_ms.get(name, 0) + (perf_counter() - started) * 1000


def count(name: str, amount: int = 1) -> None:
    if (trace := _active.get()) is not None:
        trace.counts[name] = trace.counts.get(name, 0) + amount


def traced(operation: str) -> Callable[[Callable[P, T]], Callable[P, T]]:
    def decorate(function: Callable[P, T]) -> Callable[P, T]:
        @wraps(function)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            parent = _active.get()
            trace = OperationTrace(operation, parent_trace_id=parent.trace_id if parent else None)
            token = _active.set(trace)
            started = perf_counter()
            try:
                return function(*args, **kwargs)
            except BaseException as exc:
                trace.status, trace.error_type = "error", type(exc).__name__
                raise
            finally:
                trace.total_ms = (perf_counter() - started) * 1000
                _active.reset(token)
                if (collector := _collector.get()) is not None:
                    collector.append(trace)
                logger.info("pipeline_trace %s", json.dumps(asdict(trace), sort_keys=True))

        return wrapped

    return decorate


def async_traced(
    operation: str,
) -> Callable[[Callable[P, Awaitable[T]]], Callable[P, Coroutine[Any, Any, T]]]:
    def decorate(function: Callable[P, Awaitable[T]]) -> Callable[P, Coroutine[Any, Any, T]]:
        @wraps(function)
        async def wrapped(*args: P.args, **kwargs: P.kwargs) -> T:
            parent = _active.get()
            trace = OperationTrace(operation, parent_trace_id=parent.trace_id if parent else None)
            token = _active.set(trace)
            started = perf_counter()
            try:
                return await function(*args, **kwargs)
            except BaseException as exc:
                trace.status, trace.error_type = "error", type(exc).__name__
                raise
            finally:
                trace.total_ms = (perf_counter() - started) * 1000
                _active.reset(token)
                if (collector := _collector.get()) is not None:
                    collector.append(trace)
                logger.info("pipeline_trace %s", json.dumps(asdict(trace), sort_keys=True))

        return wrapped

    return decorate
