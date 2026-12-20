"""Measure uncached, empty-cache and warm-cache document embedding requests.

No generation, retrieval queries, application DB or persistent vector writes.
uv run python -m evals.embedding_cache --output embedding-cache.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from ai.document_embeddings import DocumentEmbeddingService, EmbeddingLimits
from ai.embedding_cache import EmbeddingCache, EmbeddingScope
from ai.telemetry import collect_traces
from config import get_settings
from core.repository_snapshot import capture_repository
from evals.embedding_models import PROFILES
from evals.retrieval import _digest, _git_output
from evals.snapshot_smoke import implementation_hash


def percentile95(values: list[float]) -> float:
    if not values:
        raise ValueError("latency samples must be nonempty")
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--revision", default="6df3a37")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 3 <= args.requests <= 50:
        parser.error("requests must be between 3 and 50 per variant")
    root = Path(__file__).resolve().parents[1]
    measured = implementation_hash(root)
    try:
        manifest = capture_repository(
            root,
            revision=args.revision,
            repository_key="kt-cache-eval",
            include=["ai/chunking.py", "ai/retrieval.py"],
        )
        # Whole frozen files fit this deliberately small performance experiment.
        texts = [f.text for f in manifest.files]
        texts = [*texts, texts[0], texts[-1]]
        settings = get_settings()
        profile = PROFILES["nomic"]
        digest = _digest(settings.ollama_base_url, profile.model)
        provider = profile.build(settings.ollama_base_url)
        identity = provider.document_identity()
        if identity.artifact_digest != digest:
            raise ValueError("model identity changed before measurement")
        scope = EmbeddingScope(uuid.UUID(int=100), uuid.UUID(int=101), uuid.UUID(int=102))
        cache = EmbeddingCache()
        limits = EmbeddingLimits(batch_size=2)
        uncached = DocumentEmbeddingService(provider, limits=limits)
        cached = DocumentEmbeddingService(
            provider,
            limits=limits,
            cache=cache,
            identity=provider.document_identity,
            expected_digest=digest,
        )
        started = perf_counter()
        provider.embed_documents([texts[0]])
        warmup_ms = (perf_counter() - started) * 1000
        rows: list[dict[str, object]] = []
        latencies: dict[str, list[float]] = {
            k: [] for k in ("disabled", "empty_cache", "warm_cache")
        }

        def run(mode: str, iteration: int, service: DocumentEmbeddingService) -> list[list[float]]:
            with collect_traces() as traces:
                result = service.embed_documents(texts, scope=scope)
            record = traces[0]
            latencies[mode].append(record.total_ms)
            rows.append({"mode": mode, "iteration": iteration, "trace": asdict(record)})
            return result

        for i in range(args.requests):
            run("disabled", i, uncached)
        for i in range(args.requests):
            cache.invalidate(scope.workspace_id)
            cold = run("empty_cache", i, cached)
            warm = run("warm_cache", i, cached)
            if cold != warm:
                raise ValueError("warm cache changed an embedding value or ordering")
        if measured != implementation_hash(root) or digest != _digest(
            settings.ollama_base_url, profile.model
        ):
            raise ValueError("implementation or model changed during measurement")
        report = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "implementation_sha256": measured,
            "git_revision": _git_output(root, "rev-parse", "HEAD"),
            "source_revision": manifest.commit,
            "source_manifest_sha256": manifest.digest,
            "input_sha256": hashlib.sha256(
                json.dumps(texts, ensure_ascii=False).encode()
            ).hexdigest(),
            "inputs_per_request": len(texts),
            "unique_inputs": len(set(texts)),
            "raw_input_bytes": sum(len(t.encode("utf-8")) for t in texts),
            "model": profile.model,
            "model_digest": digest,
            "dimensions": provider.dim,
            "document_prefix": profile.document_prefix,
            "query_prefix": profile.query_prefix,
            "identity_fingerprint": identity.fingerprint(),
            "truncate": False,
            "batch_limits": asdict(limits),
            "warmup_ms": warmup_ms,
            "cache": {
                "max_entries": cache.max_entries,
                "max_payload_bytes": cache.max_bytes,
                "ttl_seconds": cache.ttl_seconds,
                "retained": cache.retained,
            },
            "python": sys.version,
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "concurrency": 1,
            "requests_per_variant": args.requests,
            "failures": 0,
            "latency_ms": {
                name: {"p50": statistics.median(values), "p95": percentile95(values)}
                for name, values in latencies.items()
            },
            "percentile_method": "nearest rank: ceil(0.95*n)-1",
            "paired_cold_warm_exact_vector_equality": True,
            "rows": rows,
            "limits": [
                "model warmed before all measurements; empty cache is not cold model startup",
                "disabled first; empty/warm paired; controlled cache state, uncontrolled CPU state",
                "small corpus and request count; no load/generalization claim",
                "no queries, generation, retrieval quality, application DB or persistent vectors",
                "LRU payload byte budget excludes count-bounded Python/key overhead",
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "latency_ms": report["latency_ms"],
                    "retained": cache.retained,
                    "requests_per_variant": args.requests,
                },
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(f"Embedding cache evaluation failed: {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
