"""Read-only HTTP CLI for scoped current symbols and exact source evidence.

uv run python -m scripts.code_discovery --kb-id UUID find-symbol Client.fetch
uv run python -m scripts.code_discovery --kb-id UUID get-source CHUNK_UUID
"""

from __future__ import annotations

import argparse
import sys
import uuid

import httpx
from pydantic import BaseModel, ValidationError

from ai.code_search_types import CodeSearchResult
from ai.reference_types import ReferenceSearchResult
from ai.types import SourceExcerpt, SymbolSearchResult


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--kb-id", type=uuid.UUID, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    find = commands.add_parser("find-symbol")
    find.add_argument("name")
    find.add_argument("--path")
    find.add_argument("--source-id", type=uuid.UUID)
    refs = commands.add_parser("find-references")
    refs.add_argument("name")
    refs.add_argument("--path", required=True)
    refs.add_argument("--source-id", type=uuid.UUID, required=True)
    refs.add_argument("--module-root", default="")
    search = commands.add_parser("search-code")
    search.add_argument("query")
    search.add_argument("--source-id", type=uuid.UUID)
    paths = search.add_mutually_exclusive_group()
    paths.add_argument("--path")
    paths.add_argument("--path-prefix")
    search.add_argument("--top-k", type=int, default=5)
    source = commands.add_parser("get-source")
    source.add_argument("chunk_id", type=uuid.UUID)
    args = parser.parse_args(argv)
    if args.command == "find-symbol":
        route = f"/knowledge-bases/{args.kb_id}/symbols"
        params = {"name": args.name}
        if args.path:
            params["path"] = args.path
        if args.source_id:
            params["source_id"] = str(args.source_id)
    elif args.command == "find-references":
        route = f"/knowledge-bases/{args.kb_id}/references"
        params = {
            "name": args.name,
            "path": args.path,
            "source_id": str(args.source_id),
            "module_root": args.module_root,
        }
    elif args.command == "search-code":
        route = f"/knowledge-bases/{args.kb_id}/code-search"
        params = {"query": args.query, "top_k": str(args.top_k)}
        for key in ("source_id", "path", "path_prefix"):
            value = getattr(args, key)
            if value is not None:
                params[key] = str(value)
    else:
        route = f"/knowledge-bases/{args.kb_id}/sources/chunks/{args.chunk_id}"
        params = {}
    try:
        with httpx.Client(timeout=10, follow_redirects=False) as client:
            with client.stream("GET", args.base_url.rstrip("/") + route, params=params) as response:
                response.raise_for_status()
                body = bytearray()
                for block in response.iter_bytes(8192):
                    body.extend(block)
                    if len(body) > 131072:
                        raise ValueError("source tool response exceeded byte budget")
        models: dict[str, type[BaseModel]] = {
            "find-symbol": SymbolSearchResult,
            "find-references": ReferenceSearchResult,
            "search-code": CodeSearchResult,
            "get-source": SourceExcerpt,
        }
        model = models[args.command]
        result = model.model_validate_json(bytes(body))
        print(result.model_dump_json(indent=2))
        return 0
    except httpx.HTTPStatusError as exc:
        print(f"Code lookup failed: HTTP {exc.response.status_code}", file=sys.stderr)
    except (httpx.HTTPError, ValueError, ValidationError):
        print(
            "Code lookup failed: connection, response schema, or response budget error",
            file=sys.stderr,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
