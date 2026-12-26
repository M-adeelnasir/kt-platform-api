"""Keep the prompt inside the model's context window.

Ollama does not reject a prompt that is too long. It silently drops part of it, which can remove
the best passages while the answer still looks normal. Whole passages are left out here instead.
"""

from __future__ import annotations

import re

# Room for the answer itself, inside the same window as the prompt.
ANSWER_TOKENS = 1024
_CHARS_PER_WORD_TOKEN = 5
_PIECES = re.compile(
    r"(?P<word>[A-Za-z]+)|(?P<other>[^\x00-\x7f]+)"
    r"|\d|\n\s*|[ \t]{2,}|[^\sA-Za-z\d\x80-\U0010ffff]{1,2}\n?"
)
_ENCODED = re.compile(r"[A-Za-z\d+/=]{32,}")


def estimate_tokens(text: str) -> int:
    """An estimate that errs high, so no tokenizer has to match the configured model.

    Checked against the Qwen2.5 tokenizer in ADR 0021.
    """
    total = 0.0
    for piece in _PIECES.finditer(text):
        if piece.lastgroup == "word":
            total += 1 + (len(piece.group()) - 1) // _CHARS_PER_WORD_TOKEN
        elif piece.lastgroup == "other":
            total += len(piece.group().encode("utf-8")) / 2
        else:
            total += 1
    encoded = sum(
        len(run.group())
        for run in _ENCODED.finditer(text)
        if any(character.isdigit() for character in run.group())
    )
    return int(total * 1.05 + encoded * 0.4) + 1


def fitting(costs: list[int], budget: int) -> list[int]:
    """Indexes of items to keep, best first. One oversized item does not block later ones."""
    kept, used = [], 0
    for index, cost in enumerate(costs):
        if used + cost <= budget:
            kept.append(index)
            used += cost
    return kept
