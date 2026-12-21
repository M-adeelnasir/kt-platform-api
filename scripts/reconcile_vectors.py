"""Retry pending retired-vector deletion for one workspace."""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict

from core.vector_cleanup import cleanup_pending_vectors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-id", required=True, type=uuid.UUID)
    parser.add_argument("--limit", type=int, default=32, choices=range(1, 129))
    args = parser.parse_args()
    print(json.dumps(asdict(cleanup_pending_vectors(args.workspace_id, limit=args.limit))))


if __name__ == "__main__":
    main()
