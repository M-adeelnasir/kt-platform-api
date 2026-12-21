"""Backfill an existing current snapshot's token/definition/import index without embedding."""

import argparse
import uuid

from core.developer_index import rebuild_current_index
from data.db import SessionLocal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-id", type=uuid.UUID, required=True)
    parser.add_argument("--kb-id", type=uuid.UUID, required=True)
    parser.add_argument("--source-id", type=uuid.UUID, required=True)
    args = parser.parse_args()
    with SessionLocal.begin() as session:
        result = rebuild_current_index(
            session,
            workspace_id=args.workspace_id,
            kb_id=args.kb_id,
            source_id=args.source_id,
        )
        print(f"Indexed {len(result.records)} chunks at commit {result.commit}")


if __name__ == "__main__":
    main()
