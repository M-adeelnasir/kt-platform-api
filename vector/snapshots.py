"""Read-only search over the legacy namespace and explicitly active snapshot indexes."""

from __future__ import annotations

import uuid

from vector.client import VectorMatch, VectorRecord, VectorStore


def snapshot_namespace(workspace_namespace: str, snapshot_id: uuid.UUID) -> str:
    if not workspace_namespace:
        raise ValueError("workspace namespace is required")
    return f"{workspace_namespace}__snapshot_{snapshot_id.hex}"


class SnapshotSearchView:
    def __init__(self, store: VectorStore, namespace: str, snapshot_ids: list[uuid.UUID]) -> None:
        self.store, self.namespace = store, namespace
        self.namespaces = [namespace, *[snapshot_namespace(namespace, sid) for sid in snapshot_ids]]

    def query(
        self,
        namespace: str,
        vector: list[float],
        top_k: int = 8,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[VectorMatch]:
        if namespace != self.namespace:
            raise ValueError("snapshot search namespace mismatch")
        hits: dict[str, VectorMatch] = {}
        for selected in self.namespaces:
            for hit in self.store.query(
                selected, vector, top_k=top_k, metadata_filter=metadata_filter
            ):
                if hit.id not in hits or hit.score > hits[hit.id].score:
                    hits[hit.id] = hit
        return sorted(hits.values(), key=lambda hit: hit.score, reverse=True)[:top_k]

    def upsert(self, namespace: str, records: list[VectorRecord]) -> None:
        raise NotImplementedError("read-only search view")

    def delete(self, namespace: str, ids: list[str]) -> None:
        raise NotImplementedError("read-only search view")

    def delete_namespace(self, namespace: str) -> None:
        raise NotImplementedError("read-only search view")
