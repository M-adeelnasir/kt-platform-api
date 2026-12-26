"""Combine a follow-up with the questions before it, so that search has a complete topic.

"And what if it fails?" matches nothing useful by itself. Joining the earlier questions was
measured against rewriting with a model and was both better and free (ADR 0020). Earlier answers
are never included: they are generated text, not evidence.
"""

from __future__ import annotations

from collections.abc import Sequence

MAX_EARLIER_QUESTIONS = 3


def joined_question(earlier: Sequence[str], question: str) -> str:
    """Earlier questions, oldest first, then the new one."""
    return " ".join([*(q.strip() for q in earlier[-MAX_EARLIER_QUESTIONS:]), question.strip()])
