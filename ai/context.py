"""Deterministic search headers and bounded expansion of stored child chunks.

Source text is never rewritten. Parent groups are pairs of consecutive chunk
ordinals within one document; every returned sibling remains individually citable.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ai.chunking import OVERLAP_WORDS, WORDS_PER_CHUNK, chunk_text

PARENT_SIZE = 2
_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


@dataclass(frozen=True)
class SearchDocument:
    id: str
    title: str | None
    markdown: str | None = None


@dataclass(frozen=True)
class EvidenceChunk:
    id: str
    document_id: str
    ordinal: int
    text: str
    title: str | None = None
    parent_key: str | None = None
    symbol: str | None = None

    @property
    def parent_id(self) -> str:
        if self.parent_key:
            return f"{self.document_id}:{self.parent_key}"
        return f"{self.document_id}:pair-v1:{self.ordinal // PARENT_SIZE}"


def _label(text: str, max_bytes: int = 512) -> str:
    # Bound metadata, normalize layout, and let JSON escape delimiters/control characters.
    return " ".join(text.split()).encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")


def markdown_sections(text: str) -> dict[int, str]:
    """ATX heading hierarchy at each live word-window start; ignore fenced code.

    This intentionally does not implement all CommonMark or Python symbol parsing.
    """
    boundaries: list[tuple[int, str]] = []
    stack: list[tuple[int, str]] = []
    fence: str | None = None
    fence_size = 0
    offset = 0
    for line in text.splitlines(keepends=True):
        marker = _FENCE.match(line)
        if marker:
            run, rest = marker.groups()
            if fence is None:
                fence, fence_size = run[0], len(run)
            elif run[0] == fence and len(run) >= fence_size and not rest.strip():
                fence = None
        elif fence is None and (heading := _HEADING.match(line)):
            level = len(heading[1])
            label = re.sub(r"[ \t]+#+[ \t]*$", "", heading[2]).strip()
            stack = [(depth, name) for depth, name in stack if depth < level]
            stack.append((level, label))
            boundaries.append((offset, " / ".join(name for _, name in stack)))
        offset += len(line)
    words = list(re.finditer(r"\S+", text))
    sections: dict[int, str] = {}
    cursor, current = 0, ""
    for ordinal, start in enumerate(range(0, len(words), WORDS_PER_CHUNK - OVERLAP_WORDS)):
        while cursor < len(boundaries) and boundaries[cursor][0] <= words[start].start():
            current = boundaries[cursor][1]
            cursor += 1
        sections[ordinal] = current
        if start + WORDS_PER_CHUNK >= len(words):
            break
    return sections


def search_texts(
    chunks: Sequence[EvidenceChunk], documents: Mapping[str, SearchDocument]
) -> dict[str, str]:
    """Build lexical representations; add sections only when stored windows still match."""
    sections: dict[str, dict[int, str]] = {}
    windows: dict[str, list[str]] = {}
    for document_id, source in documents.items():
        if source.markdown is not None:
            sections[document_id] = markdown_sections(source.markdown)
            windows[document_id] = [p.text for p in chunk_text(source.markdown)]
    result = {}
    for chunk in chunks:
        document = documents.get(chunk.document_id)
        title = _label(document.title or "") if document else ""
        section = ""
        original = windows.get(chunk.document_id, [])
        if 0 <= chunk.ordinal < len(original) and original[chunk.ordinal] == chunk.text:
            section = _label(sections[chunk.document_id].get(chunk.ordinal, ""))
        headers = []
        if title:
            headers.append(f"Title: {json.dumps(title, ensure_ascii=False)}")
        if section:
            headers.append(f"Section: {json.dumps(section, ensure_ascii=False)}")
        if chunk.symbol:
            headers.append(f"Symbol: {json.dumps(_label(chunk.symbol), ensure_ascii=False)}")
        result[chunk.id] = "\n".join([*headers, "", chunk.text]) if headers else chunk.text
    return result


def embedding_text(title: str | None, text: str) -> str:
    """What is embedded when titles are enabled. The stored and cited text stays unchanged."""
    label = _label(title or "")
    return f"Title: {label}\n\n{text}" if label else text


def context_block(index: int, document_id: str, text: str, title: str | None) -> str:
    label = title or f"document {document_id}"
    return f"[{index}] (source: {label})\n{text}"


def render_context(chunks: Sequence[EvidenceChunk]) -> str:
    return "\n\n".join(
        context_block(i, c.document_id, c.text, c.title) for i, c in enumerate(chunks, 1)
    )


@dataclass(frozen=True)
class ContextPlan:
    chunks: list[EvidenceChunk]
    roles: dict[str, str]
    parent_ids: dict[str, str]
    skipped: dict[str, str]
    rendered_bytes: int


def plan_context(
    anchors: Sequence[EvidenceChunk],
    members: Sequence[EvidenceChunk],
    *,
    expand: bool,
    max_bytes: int = 16384,
    max_chunks: int = 12,
) -> ContextPlan:
    """Keep fitting ranked anchors first, then siblings; never slice source text.

    Callers must supply authorized rows. Even with excess supplied members, only a
    matching document and pair ordinal can expand an accepted anchor. No recursion.
    """
    if type(max_bytes) is not int or max_bytes < 1 or type(max_chunks) is not int or max_chunks < 1:
        raise ValueError("context limits must be positive integers")
    identities: dict[str, EvidenceChunk] = {}
    positions: dict[tuple[str, int], str] = {}
    for chunk in [*anchors, *members]:
        if chunk.ordinal < 0:
            raise ValueError("negative child ordinal")
        if chunk.id in identities and identities[chunk.id] != chunk:
            raise ValueError("inconsistent chunk identity")
        key = (chunk.document_id, chunk.ordinal)
        if key in positions and positions[key] != chunk.id:
            raise ValueError("duplicate document ordinal")
        identities[chunk.id] = chunk
        positions[key] = chunk.id
    selected: list[EvidenceChunk] = []
    parents: dict[str, list[EvidenceChunk]] = {}
    for chunk in identities.values():
        parents.setdefault(chunk.parent_id, []).append(chunk)
    roles: dict[str, str] = {}
    skipped: dict[str, str] = {}
    size = 0

    def add(chunk: EvidenceChunk, role: str) -> None:
        nonlocal size
        if chunk.id in roles or chunk.id in skipped:
            return
        block = context_block(len(selected) + 1, chunk.document_id, chunk.text, chunk.title)
        extra = len(block.encode("utf-8")) + (2 if selected else 0)
        if len(selected) >= max_chunks:
            skipped[chunk.id] = "chunk_budget"
        elif size + extra > max_bytes:
            skipped[chunk.id] = "byte_budget"
        else:
            selected.append(chunk)
            roles[chunk.id] = role
            size += extra

    for anchor in anchors:
        add(anchor, "matched")
    if expand:
        for anchor in list(selected):
            for sibling in sorted(parents[anchor.parent_id], key=lambda c: c.ordinal):
                add(sibling, "parent_context")
    return ContextPlan(
        selected,
        roles,
        {c.id: c.parent_id for c in selected},
        skipped,
        size,
    )
