"""Run/resume a bounded read-only investigation. Checkpoint files can contain source text."""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

from core.code_tools import ReadOnlyCodeTools, ToolBinding
from core.investigation import (
    InvestigationState,
    InvestigationTarget,
    investigate,
    load_checkpoint,
    save_checkpoint,
)


def _main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb-id", type=uuid.UUID, required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--name")
    parser.add_argument("--path")
    parser.add_argument("--source-id", type=uuid.UUID)
    args = parser.parse_args()
    binding = ToolBinding(base_url=args.base_url, knowledge_base_id=args.kb_id)
    if args.resume:
        state = load_checkpoint(args.state)
    else:
        if not args.name or args.state.exists():
            parser.error("a new investigation requires --name and a new checkpoint path")
        state = InvestigationState(
            binding=binding,
            target=InvestigationTarget(
                name=args.name,
                path=args.path,
                source_id=args.source_id,
            ),
        )
    if state.binding != binding:
        parser.error("checkpoint belongs to a different API/KB binding")
    try:
        asyncio.run(investigate(state, ReadOnlyCodeTools(binding)))
    except KeyboardInterrupt:
        return 130
    finally:
        save_checkpoint(args.state, state)
    print(state.model_dump_json(indent=2))
    return 0 if state.status == "complete" else 1


def main() -> int:
    try:
        return _main()
    except (OSError, ValueError):
        print("Investigation failed: configuration or checkpoint error", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
