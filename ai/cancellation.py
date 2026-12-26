"""Lets a long model call notice that nobody is waiting for its answer any more."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class RequestCancelled(RuntimeError):
    """The caller went away. Never an abstention and never a service failure."""


_cancelled: ContextVar[Callable[[], bool] | None] = ContextVar("kt_cancelled", default=None)


@contextmanager
def cancellable(cancelled: Callable[[], bool]) -> Iterator[None]:
    token = _cancelled.set(cancelled)
    try:
        yield
    finally:
        _cancelled.reset(token)


def cancellation_active() -> bool:
    return _cancelled.get() is not None


def checkpoint() -> None:
    check = _cancelled.get()
    if check is not None and check():
        raise RequestCancelled("request cancelled")
