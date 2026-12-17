"""Small-corpus BM25 with identifier-aware tokens and pre-ranking scope filters.

This index is immutable after construction. Live callers rebuild it from bounded,
committed DB rows; a larger persistent lexical backend is a separate scale decision.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass

from vector.client import VectorMatch


def tokenize(text: str) -> list[str]:
    tokens = []
    for identifier in re.findall(r"[^\W_]+(?:_[^\W_]+)*", text, flags=re.UNICODE):
        whole = identifier.casefold()
        tokens.append(whole)
        split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", identifier)
        split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", split).replace("_", " ")
        tokens.extend(part for part in dict.fromkeys(split.casefold().split()) if part != whole)
    return tokens


@dataclass(frozen=True)
class LexicalRecord:
    id: str
    text: str
    metadata: Mapping[str, str | int | float | bool]


class BM25Index:
    def __init__(
        self, namespace: str, records: list[LexicalRecord], *, k1: float = 1.2, b: float = 0.75
    ) -> None:
        if not namespace:
            raise ValueError("namespace is required for lexical indexing")
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")
        if len({r.id for r in records}) != len(records):
            raise ValueError("lexical record IDs must be unique")
        self.namespace = namespace
        self.k1, self.b = k1, b
        self._records = {r.id: LexicalRecord(r.id, r.text, dict(r.metadata)) for r in records}
        self._lengths: dict[str, int] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        for record in records:
            counts = Counter(tokenize(record.text))
            self._lengths[record.id] = counts.total()
            for term, frequency in counts.items():
                self._postings[term][record.id] = frequency

    def query(
        self,
        namespace: str,
        text: str,
        *,
        top_k: int,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[VectorMatch]:
        if namespace != self.namespace:
            raise ValueError("lexical index namespace does not match request")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        allowed = {
            rid
            for rid, record in self._records.items()
            if not metadata_filter
            or all(record.metadata.get(k) == v for k, v in metadata_filter.items())
        }
        if not allowed:
            return []
        average_length = sum(self._lengths[rid] for rid in allowed) / len(allowed)
        if not average_length:
            return []
        scores: dict[str, float] = defaultdict(float)
        for term in dict.fromkeys(tokenize(text)):
            postings = self._postings.get(term, {})
            present = allowed.intersection(postings)
            if not present:
                continue
            idf = math.log1p((len(allowed) - len(present) + 0.5) / (len(present) + 0.5))
            for rid in present:
                frequency = postings[rid]
                normalization = self.k1 * (
                    1 - self.b + self.b * self._lengths[rid] / average_length
                )
                scores[rid] += idf * frequency * (self.k1 + 1) / (frequency + normalization)
        return [
            VectorMatch(rid, score, dict(self._records[rid].metadata))
            for rid, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        ]
