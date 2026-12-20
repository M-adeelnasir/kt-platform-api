"""Real Git -> isolated SQLite -> configured embeddings -> live retrieval -> original source.

No production DB/vector writes. Answer generation is optional. This is a functional
smoke report, not a retrieval-quality benchmark or a PostgreSQL deployment test.
uv run python -m evals.snapshot_smoke --output snapshot-smoke.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import platform
import sys
import uuid
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from sqlalchemy import JSON, MetaData, create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ai.code_chunking import AST_POLICY, WORD_POLICY
from ai.nli import NliPair, NliScores
from ai.providers import get_llm
from ai.rag import ContextChunk, generate_grounded_answer, retrieve
from ai.verification import verify_claims
from config import get_settings
from config.settings import Settings
from core.provenance import verified_sources
from core.repository_ingest import publish_snapshot
from core.repository_snapshot import capture_repository
from data.db import Base
from data.models import KnowledgeBase, Member, Source, Workspace
from evals.embedding_models import PROFILES
from evals.recording import RecordingLLM
from evals.retrieval import _digest, _git_output
from vector.client import InMemoryVectorStore


class NoNli:
    def score(self, pairs: list[NliPair]) -> list[NliScores | None]:
        raise AssertionError("static source facts must not use NLI scores")


def source_fact_challenges(context: list[ContextChunk]) -> list[dict[str, object]]:
    positions = [(i, f) for i, c in enumerate(context, 1) for f in c.source_facts]
    if not positions:
        raise ValueError("no complete definitions fit in retrieved evidence")
    position, fact = positions[0]
    chunk = context[position - 1]
    assert chunk.source is not None
    good = {"kind": "source_fact", "fact_id": fact.id, "citations": [position]}
    samples = [
        ("catalogued_fact", good, context, False),
        ("invented_fact", {**good, "fact_id": "sf_" + "0" * 64}, context, True),
        ("free_text_bypass", {**good, "text": "It never fails."}, context, True),
        ("wrong_citation", {**good, "citations": [len(context) + 1]}, context, True),
        (
            "runtime_behavior",
            {"kind": "code_behavior", "text": "It never fails.", "citations": [position]},
            context,
            True,
        ),
        (
            "code_as_prose",
            {"kind": "prose", "text": "It never fails.", "citations": [position]},
            context,
            True,
        ),
        (
            "uncatalogued_chunk",
            {**good, "citations": [1]},
            [replace(chunk, chunk_id="wrong-chunk", source_facts=())],
            True,
        ),
        (
            "old_fact_new_commit",
            {**good, "citations": [1]},
            [replace(chunk, source=chunk.source.model_copy(update={"commit": "0" * 40}))],
            True,
        ),
    ]
    rows = []
    for name, candidate, evidence, expected_abstention in samples:
        raw = json.dumps({"claims": [candidate], "abstained": False})
        answer = verify_claims(raw, evidence, NoNli())
        rows.append(
            {
                "case": name,
                "expected_abstention": expected_abstention,
                "result": answer.model_dump(),
                "passed": answer.abstained == expected_abstention
                and (expected_abstention or answer.answer == fact.text),
            }
        )
    return rows


def implementation_hash(root: Path) -> str:
    paths = [root / "pyproject.toml", root / "uv.lock"]
    for directory in (
        "ai",
        "app",
        "core",
        "data",
        "config",
        "vector",
        "evals",
        "scripts",
        "alembic",
    ):
        paths.extend((root / directory).rglob("*.py"))
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repository-key", default="kt-platform-api")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--include", action="append")
    parser.add_argument("--chunking-policy", choices=[WORD_POLICY, AST_POLICY], default=WORD_POLICY)
    parser.add_argument("--source-facts", action="store_true")
    parser.add_argument(
        "--generate", action="store_true", help="requires --source-facts; runs local LLM"
    )
    parser.add_argument("--expect-source-symbol")
    parser.add_argument("--expect-source-parameter")
    parser.add_argument("--mcp-symbol", help="exercise MCP tools and checkpoint workflow")
    parser.add_argument("--references-symbol", help="exercise one-hop API/MCP reference candidates")
    parser.add_argument("--references-path")
    parser.add_argument("--module-root", default="")
    parser.add_argument("--expect-reference-path")
    parser.add_argument("--code-query", help="exercise bounded BM25 code search through API/MCP")
    parser.add_argument("--code-path")
    parser.add_argument(
        "--symbol", help="also exercise the symbol API and read-only CLI in process"
    )
    parser.add_argument(
        "--question", default="What default word-window size and overlap are configured?"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.generate and not args.source_facts:
        parser.error("--generate requires --source-facts")
    if (args.expect_source_symbol or args.expect_source_parameter) and not args.generate:
        parser.error("expected facts require --generate")
    root = Path(__file__).resolve().parents[1]
    try:
        measured_code = implementation_hash(root)
        manifest = capture_repository(
            args.repo,
            revision=args.revision,
            repository_key=args.repository_key,
            include=args.include or ["ai/chunking.py"],
            policy=args.chunking_policy,
        )
        profile = PROFILES["nomic"]
        base_url = get_settings().ollama_base_url
        digest = _digest(base_url, profile.model)
        embedder = profile.build(base_url)
        engine = create_engine(
            "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
        metadata = MetaData()
        for table in Base.metadata.sorted_tables:
            copied = table.to_metadata(metadata)
            for column in copied.c:
                if isinstance(column.type, JSONB):
                    column.type = JSON()
        metadata.create_all(engine)
        try:
            with Session(engine, expire_on_commit=False) as session:
                workspace_id = uuid.uuid5(uuid.NAMESPACE_URL, "kt:snapshot-smoke:workspace")
                kb_id = uuid.uuid5(workspace_id, "kb")
                source_id = uuid.uuid5(kb_id, manifest.repository_key)
                workspace = Workspace(
                    id=workspace_id, name="isolated smoke", pinecone_namespace="snapshot_smoke"
                )
                kb = KnowledgeBase(id=kb_id, workspace_id=workspace_id, subject_person_name="smoke")
                source = Source(
                    id=source_id,
                    workspace_id=workspace_id,
                    knowledge_base_id=kb_id,
                    type="repository_snapshot",
                    status="manual",
                )
                session.add_all([workspace, kb, source])
                member = Member(
                    id=uuid.uuid5(workspace_id, "member"),
                    workspace_id=workspace_id,
                    external_user_id="isolated-source-tool-smoke",
                )
                session.add(member)
                session.commit()
                store = InMemoryVectorStore()
                started = perf_counter()
                publication = publish_snapshot(
                    session,
                    workspace=workspace,
                    knowledge_base_id=kb_id,
                    source_id=source_id,
                    manifest=manifest,
                    embedder=embedder,
                    store=store,
                    embedding_profile=f"{profile.model}@{digest}:dim{profile.dimensions}:nomic-prefix-v1",
                )
                publication_ms = (perf_counter() - started) * 1000
                settings = Settings(
                    _env_file=None,
                    retrieval_mode="hybrid",
                    rerank_enabled=False,
                    search_context_enabled=False,
                    parent_expansion_enabled=False,
                    context_budget_enabled=False,
                    verification_enabled=args.source_facts,
                )
                with (
                    patch("ai.rag.get_embedder", return_value=embedder),
                    patch("ai.rag.get_vector_store", return_value=store),
                    patch("ai.rag.get_settings", return_value=settings),
                ):
                    started = perf_counter()
                    retrieved = retrieve(
                        session,
                        workspace=workspace,
                        knowledge_base_id=kb_id,
                        query=args.question,
                        top_k=3,
                    )
                    retrieval_ms = (perf_counter() - started) * 1000
                if not retrieved or any(c.source is None for c in retrieved):
                    raise ValueError("live retrieval did not return verified repository evidence")
                started = perf_counter()
                resolved = verified_sources(
                    session,
                    workspace_id=workspace_id,
                    knowledge_base_id=kb_id,
                    chunk_ids=[c.chunk_id for c in retrieved],
                )
                lookup_ms = (perf_counter() - started) * 1000
                files = {f.path: f for f in manifest.files}
                for evidence in resolved.values():
                    ref = evidence.reference
                    original = files[ref.path]
                    if (
                        ref.commit != manifest.commit
                        or ref.blob != original.blob
                        or evidence.text != original.text[ref.start_char : ref.end_char]
                        or not evidence.is_current
                    ):
                        raise ValueError("resolved source differs from captured Git evidence")
                context = [
                    ContextChunk(
                        chunk_id=str(c.chunk_id),
                        document_id=str(c.document_id),
                        text=c.text,
                        title=c.title,
                        url=c.url,
                        source=c.source,
                        source_facts=c.source_facts,
                    )
                    for c in retrieved
                ]
                challenges = source_fact_challenges(context) if args.source_facts else []
                generation = None
                if args.generate:
                    base_settings = get_settings()
                    model_digest = _digest(base_settings.ollama_base_url, base_settings.llm_model)
                    recorder = RecordingLLM(get_llm())
                    print("Generating from the committed-source catalogue...", flush=True)
                    started = perf_counter()
                    with (
                        patch("ai.rag.get_settings", return_value=settings),
                        patch("ai.rag.get_llm", return_value=recorder),
                    ):
                        answer = generate_grounded_answer(args.question, context)
                    if model_digest != _digest(
                        base_settings.ollama_base_url, base_settings.llm_model
                    ):
                        raise ValueError("generation artifact changed during source-fact smoke")
                    selected = [c.source_fact for c in answer.claims if c.source_fact is not None]
                    accepted = (
                        not answer.abstained
                        and bool(selected)
                        and all(
                            f.source.commit == manifest.commit
                            and (
                                args.expect_source_symbol is None
                                or f.symbol == args.expect_source_symbol
                            )
                            and (
                                args.expect_source_parameter is None
                                or f.parameter == args.expect_source_parameter
                            )
                            for f in selected
                        )
                    )
                    generation = {
                        "model": base_settings.llm_model,
                        "digest": model_digest,
                        "temperature": 0.0,
                        "num_ctx": base_settings.llm_num_ctx,
                        "elapsed_ms": (perf_counter() - started) * 1000,
                        "raw_result": recorder.last.model_dump() if recorder.last else None,
                        "answer": answer.model_dump(),
                        "acceptance_check_passed": accepted,
                        "expected_symbol": args.expect_source_symbol,
                        "expected_parameter": args.expect_source_parameter,
                    }
                symbol_tools = None
                mcp_tools = None
                reference_tools = None
                if args.symbol or args.mcp_symbol or args.references_symbol:
                    from fastapi.testclient import TestClient

                    from app.deps import RequestContext, db_session, get_request_context
                    from app.main import create_app
                    from scripts.code_discovery import main as code_cli

                    app = create_app()
                    app.dependency_overrides[db_session] = lambda: session
                    app.dependency_overrides[get_request_context] = lambda: RequestContext(
                        workspace, member
                    )
                    symbol_name = args.symbol or args.mcp_symbol or args.references_symbol
                    started = perf_counter()
                    with TestClient(app) as api:
                        response = api.get(
                            f"/knowledge-bases/{kb_id}/symbols", params={"name": symbol_name}
                        )
                        response.raise_for_status()
                        symbols = response.json()
                    if not symbols["matches"]:
                        raise ValueError("symbol smoke did not find a complete definition")
                    cli_outputs = []
                    for command in [
                        ["find-symbol", symbol_name],
                        ["get-source", symbols["matches"][0]["chunk_id"]],
                    ]:
                        output = io.StringIO()
                        with (
                            patch(
                                "scripts.code_discovery.httpx.Client",
                                side_effect=lambda **kw: TestClient(app),
                            ),
                            redirect_stdout(output),
                        ):
                            code = code_cli(
                                ["--base-url", "http://testserver", "--kb-id", str(kb_id), *command]
                            )
                        if code != 0:
                            raise ValueError("read-only CLI smoke failed")
                        cli_outputs.append(json.loads(output.getvalue()))
                    accepted = (
                        cli_outputs[0] == symbols
                        and cli_outputs[1]["is_current"]
                        and all(
                            f["source"]["commit"] == manifest.commit for f in symbols["matches"]
                        )
                    )
                    if not accepted:
                        raise ValueError(
                            "symbol/CLI source identity differs from captured revision"
                        )
                    symbol_tools = {
                        "symbol": symbol_name,
                        "api_result": symbols,
                        "cli_find_symbol": cli_outputs[0],
                        "cli_get_source": cli_outputs[1],
                        "elapsed_ms": (perf_counter() - started) * 1000,
                        "acceptance_check_passed": accepted,
                        "transport": (
                            "FastAPI and CLI through in-process TestClient; no network server"
                        ),
                    }
                    if args.mcp_symbol:
                        from core.code_tools import ToolBinding
                        from evals.mcp_smoke import exercise_mcp

                        mcp_tools = asyncio.run(
                            exercise_mcp(
                                app,
                                ToolBinding(base_url="http://testserver", knowledge_base_id=kb_id),
                                args.mcp_symbol,
                            )
                        )
                    if args.references_symbol:
                        from ai.reference_types import ReferenceTarget
                        from core.code_tools import ToolBinding
                        from evals.reference_smoke import exercise_references

                        if not args.references_path:
                            raise ValueError("reference smoke requires --references-path")
                        reference_tools = asyncio.run(
                            exercise_references(
                                app,
                                ToolBinding(base_url="http://testserver", knowledge_base_id=kb_id),
                                ReferenceTarget(
                                    name=args.references_symbol,
                                    path=args.references_path,
                                    source_id=source_id,
                                    module_root=args.module_root,
                                ),
                                args.expect_reference_path,
                            )
                        )
                code_search_tools = None
                if args.code_query:
                    from ai.code_search_types import CodeSearchRequest
                    from app.deps import RequestContext, db_session, get_request_context
                    from app.main import create_app
                    from core.code_tools import ToolBinding
                    from evals.code_search_smoke import exercise_code_search

                    if not args.code_path:
                        raise ValueError("code search smoke requires --code-path")
                    search_app = create_app()
                    search_app.dependency_overrides[db_session] = lambda: session
                    search_app.dependency_overrides[get_request_context] = lambda: RequestContext(
                        workspace, member
                    )
                    code_search_tools = asyncio.run(
                        exercise_code_search(
                            search_app,
                            ToolBinding(base_url="http://testserver", knowledge_base_id=kb_id),
                            CodeSearchRequest(
                                query=args.code_query,
                                source_id=source_id,
                                path=args.code_path,
                                top_k=3,
                            ),
                        )
                    )
                payload = {
                    "schema_version": 1,
                    "generated_at": datetime.now(UTC).isoformat(),
                    "snapshot_commit": manifest.commit,
                    "snapshot_tree": manifest.tree,
                    "manifest_sha256": manifest.digest,
                    "chunking_policy": manifest.policy,
                    "include": list(manifest.include),
                    "publication": asdict(publication),
                    "question": args.question,
                    "embed_model": profile.model,
                    "embed_digest": digest,
                    "embed_dim": profile.dimensions,
                    "document_prefix": profile.document_prefix,
                    "query_prefix": profile.query_prefix,
                    "embedding_truncate": False,
                    "publication_ms": publication_ms,
                    "retrieval_ms": retrieval_ms,
                    "source_lookup_ms": lookup_ms,
                    "evidence": [e.model_dump() for e in resolved.values()],
                    "storage": "isolated SQLite with JSON-compatible DDL + exact cosine vectors",
                    "live_retrieval_adapter_exercised": True,
                    "answer_generation_run": args.generate,
                    "source_facts": [f.model_dump() for c in retrieved for f in c.source_facts],
                    "source_fact_challenges": challenges,
                    "generation": generation,
                    "symbol_tools": symbol_tools,
                    "mcp_tools": mcp_tools,
                    "reference_tools": reference_tools,
                    "code_search_tools": code_search_tools,
                    "production_database_or_vectors_written": False,
                    "quality_or_load_benchmark": False,
                    "implementation_sha256": measured_code,
                    "implementation_starting_revision": _git_output(root, "rev-parse", "HEAD"),
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                }
        finally:
            engine.dispose()
        if digest != _digest(base_url, profile.model) or measured_code != implementation_hash(root):
            raise ValueError("embedding artifact or implementation changed during smoke validation")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"Snapshot smoke failed: {type(exc).__name__}", file=sys.stderr)
        return 2
    print(f"Saved {args.output}")
    return (
        0
        if all(r["passed"] for r in challenges)
        and (generation is None or generation["acceptance_check_passed"])
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
