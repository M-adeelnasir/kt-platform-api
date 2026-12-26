"""Compare `ai.token_budget.estimate_tokens` with a real tokenizer on this repository's files.

uv run --extra rerank python -m evals.token_estimate --tokenizer tokenizer.json --output report.json

Get tokenizer.json from the model's page, such as huggingface.co/Qwen/Qwen2.5-7B-Instruct.
A ratio below 1 means the estimate was too low, which is the unsafe direction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from ai.chunking import chunk_text
from ai.token_budget import estimate_tokens

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = ("**/*.py", "**/*.md", "**/*.json", "*.lock", "**/*.yml")
CHUNKS_PER_FILE = 6


def samples() -> dict[str, str]:
    generator = random.Random(1)
    return {
        "german": "Die Wissensübergabe zwischen Mitarbeitenden erfordert Dokumentation. " * 30,
        "chinese": "知识转移需要结构化的文档和清晰的责任划分。" * 30,
        "arabic": "يتطلب نقل المعرفة توثيقا منظما ومسؤوليات واضحة. " * 30,
        "hexadecimal": " ".join(f"{generator.getrandbits(128):032x}" for _ in range(100)),
        "base64": "aGVsbG8gd29ybGQgdGhpcyBpcyBhIHRlc3Qgc3RyaW5n" * 30,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))

    def ratio(text: str) -> float:
        return estimate_tokens(text) / len(tokenizer.encode(text).ids)

    groups: dict[str, list[float]] = defaultdict(list)
    for pattern in PATTERNS:
        for path in sorted(ROOT.glob(pattern)):
            if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
                continue
            for chunk in chunk_text(path.read_text(encoding="utf-8"))[:CHUNKS_PER_FILE]:
                if len(chunk.text) >= 200:
                    groups[path.suffix].append(ratio(chunk.text))
    payload = {
        "schema_version": 1,
        "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        "chunks": sum(map(len, groups.values())),
        "estimate_over_actual": {
            suffix: {
                "chunks": len(values),
                "min": round(min(values), 3),
                "median": round(statistics.median(values), 3),
                "max": round(max(values), 3),
            }
            for suffix, values in sorted(groups.items())
        },
        "samples": {name: round(ratio(text), 3) for name, text in samples().items()},
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
