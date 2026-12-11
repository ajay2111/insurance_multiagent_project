"""In-memory vector store used as a dependency-free fallback and in tests."""

import math
import threading

from apps.rag.errors import VectorStoreError

from .base import (
    BaseVectorStore,
    SearchHit,
    collection_name_for,
    tenant_key,
)


def _cosine(a, b):
    denominator = math.sqrt(sum(x * x for x in a)) * math.sqrt(
        sum(y * y for y in b)
    )
    if denominator == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / denominator


class MemoryVectorStore(BaseVectorStore):
    def __init__(self):
        self._lock = threading.RLock()
        self._collections = {}  # name -> dimension
        self._points = {}  # name -> {id: (vector, payload)}

    def ensure_collection(self, tenant, dimension):
        if dimension <= 0:
            raise VectorStoreError("Embedding dimension must be greater than zero.")
        name = collection_name_for(tenant)
        with self._lock:
            existing = self._collections.get(name)
            if existing is not None and existing != dimension:
                raise VectorStoreError(
                    "Embedding dimension does not match the existing "
                    "vector collection."
                )
            self._collections[name] = dimension
            self._points.setdefault(name, {})
        return name

    def collection_exists(self, tenant):
        with self._lock:
            return collection_name_for(tenant) in self._collections

    def delete_collection(self, tenant):
        name = collection_name_for(tenant)
        with self._lock:
            self._collections.pop(name, None)
            self._points.pop(name, None)

    def upsert(self, tenant, points):
        points = list(points)
        if not points:
            return 0
        self.validate_points(tenant, points)

        name = collection_name_for(tenant)
        with self._lock:
            if name not in self._collections:
                raise VectorStoreError("Vector collection does not exist.")
            dimension = self._collections[name]
            for point in points:
                if len(point.vector) != dimension:
                    raise VectorStoreError(
                        "Vector dimension does not match the collection."
                    )
                self._points[name][point.id] = (
                    list(point.vector),
                    dict(point.payload),
                )
        return len(points)

    def delete_points(self, tenant, point_ids):
        point_ids = [point_id for point_id in point_ids if point_id]
        if not point_ids:
            return 0
        name = collection_name_for(tenant)
        with self._lock:
            collection = self._points.get(name, {})
            removed = 0
            for point_id in point_ids:
                if point_id in collection:
                    del collection[point_id]
                    removed += 1
        return removed

    def delete_document(self, tenant, document_id):
        name = collection_name_for(tenant)
        with self._lock:
            collection = self._points.get(name, {})
            stale = [
                point_id
                for point_id, (_, payload) in collection.items()
                if int(payload.get("document_id", -1)) == int(document_id)
            ]
            for point_id in stale:
                del collection[point_id]
        return len(stale)

    def list_document_point_ids(self, tenant, document_id):
        name = collection_name_for(tenant)
        with self._lock:
            return [
                point_id
                for point_id, (_, payload) in self._points.get(name, {}).items()
                if int(payload.get("document_id", -1)) == int(document_id)
            ]

    def search(
        self,
        tenant,
        vector,
        *,
        limit=10,
        claim_id=None,
        document_id=None,
        page_number=None,
        score_threshold=None,
    ):
        vector = list(vector or [])
        if not vector:
            raise VectorStoreError("A query vector is required.")

        name = collection_name_for(tenant)
        expected_tenant = tenant_key(tenant)
        results = []
        with self._lock:
            for point_id, (stored_vector, payload) in self._points.get(
                name, {}
            ).items():
                if str(payload.get("tenant_id")) != expected_tenant:
                    continue
                if claim_id is not None and int(payload.get("claim_id", -1)) != int(
                    claim_id
                ):
                    continue
                if document_id is not None and int(
                    payload.get("document_id", -1)
                ) != int(document_id):
                    continue
                if page_number is not None and int(
                    payload.get("page_number", -1)
                ) != int(page_number):
                    continue
                score = _cosine(vector, stored_vector)
                if score_threshold is not None and score < score_threshold:
                    continue
                results.append(SearchHit(id=point_id, score=score, payload=payload))

        results.sort(key=lambda hit: hit.score, reverse=True)
        return results[: max(int(limit), 1)]

    def count(self, tenant, *, claim_id=None, document_id=None):
        name = collection_name_for(tenant)
        with self._lock:
            total = 0
            for _, payload in self._points.get(name, {}).values():
                if claim_id is not None and int(payload.get("claim_id", -1)) != int(
                    claim_id
                ):
                    continue
                if document_id is not None and int(
                    payload.get("document_id", -1)
                ) != int(document_id):
                    continue
                total += 1
        return total

    def close(self):
        pass
