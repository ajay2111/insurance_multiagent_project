"""Qdrant vector store adapter.

Supports both a Qdrant server (``RAG_QDRANT_URL``) and qdrant-client's embedded
local mode (``RAG_QDRANT_LOCATION``, default ``:memory:``). The embedded mode is
used by the default test suite, so tests exercise the real adapter and filter
logic without an external service.
"""

import logging
import threading

from apps.rag.errors import VectorStoreError

from .base import (
    BaseVectorStore,
    SearchHit,
    VectorPoint,
    collection_name_for,
    tenant_key,
)

logger = logging.getLogger("apps.rag.vectorstore")

_EMBEDDING_DIMENSION = 0


class QdrantVectorStore(BaseVectorStore):
    def __init__(self, *, url="", location=":memory:", api_key="", timeout=10):
        try:
            from qdrant_client import QdrantClient
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise VectorStoreError(
                "qdrant-client is not installed."
            ) from exc

        self._lock = threading.RLock()
        try:
            if url:
                self._client = QdrantClient(
                    url=url,
                    api_key=api_key or None,
                    timeout=timeout,
                )
            else:
                self._client = QdrantClient(location=location)
        except Exception as exc:
            raise VectorStoreError(
                "Vector store client could not be initialised."
            ) from exc

    # -- collection management -------------------------------------------

    def ensure_collection(self, tenant, dimension):
        if dimension <= 0:
            raise VectorStoreError("Embedding dimension must be greater than zero.")

        name = collection_name_for(tenant)
        with self._lock:
            try:
                if self._client.collection_exists(name):
                    existing = self._collection_dimension(name)
                    if existing != dimension:
                        raise VectorStoreError(
                            "Embedding dimension does not match the existing "
                            "vector collection."
                        )
                    return name

                from qdrant_client.models import Distance, VectorParams

                self._client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(
                        size=dimension, distance=Distance.COSINE
                    ),
                )
                logger.info(
                    "rag_collection_created collection=%s dimension=%s",
                    name,
                    dimension,
                )
                return name
            except VectorStoreError:
                raise
            except Exception as exc:
                logger.exception("rag_collection_ensure_failed collection=%s", name)
                raise VectorStoreError(
                    "Vector collection could not be prepared."
                ) from exc

    def _collection_dimension(self, name):
        info = self._client.get_collection(name)
        vectors = info.config.params.vectors
        try:
            if isinstance(vectors, dict):
                first = next(iter(vectors.values()))
                return int(first.size)
            return int(vectors.size)
        except Exception as exc:
            raise VectorStoreError(
                "Vector collection configuration is invalid."
            ) from exc

    def collection_exists(self, tenant):
        with self._lock:
            return self._client.collection_exists(collection_name_for(tenant))

    def delete_collection(self, tenant):
        name = collection_name_for(tenant)
        with self._lock:
            try:
                if self._client.collection_exists(name):
                    self._client.delete_collection(name)
            except Exception as exc:
                logger.exception("rag_collection_delete_failed collection=%s", name)
                raise VectorStoreError(
                    "Vector collection could not be deleted."
                ) from exc

    # -- writes ----------------------------------------------------------

    def upsert(self, tenant, points):
        points = list(points)
        if not points:
            return 0
        self.validate_points(tenant, points)

        name = collection_name_for(tenant)
        from qdrant_client.models import PointStruct

        with self._lock:
            try:
                structs = [
                    PointStruct(
                        id=point.id,
                        vector=list(point.vector),
                        payload=dict(point.payload),
                    )
                    for point in points
                ]
                self._client.upsert(collection_name=name, points=structs)
            except Exception as exc:
                logger.exception(
                    "rag_vectors_upsert_failed collection=%s points=%s",
                    name,
                    len(points),
                )
                raise VectorStoreError("Vectors could not be stored.") from exc

        logger.info(
            "rag_vectors_upserted collection=%s points=%s", name, len(points)
        )
        return len(points)

    def delete_points(self, tenant, point_ids):
        point_ids = [point_id for point_id in point_ids if point_id]
        if not point_ids:
            return 0

        name = collection_name_for(tenant)
        from qdrant_client.models import PointIdsList

        with self._lock:
            try:
                if not self._client.collection_exists(name):
                    return 0
                self._client.delete(
                    collection_name=name,
                    points_selector=PointIdsList(points=point_ids),
                )
            except Exception as exc:
                logger.exception(
                    "rag_vectors_delete_failed collection=%s points=%s",
                    name,
                    len(point_ids),
                )
                raise VectorStoreError("Vectors could not be deleted.") from exc

        logger.info(
            "rag_vectors_deleted collection=%s points=%s", name, len(point_ids)
        )
        return len(point_ids)

    def delete_document(self, tenant, document_id):
        name = collection_name_for(tenant)
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_filter = Filter(
            must=[
                FieldCondition(
                    key="tenant_id", match=MatchValue(value=tenant_key(tenant))
                ),
                FieldCondition(
                    key="document_id", match=MatchValue(value=int(document_id))
                ),
            ]
        )

        with self._lock:
            try:
                if not self._client.collection_exists(name):
                    return 0
                self._client.delete(
                    collection_name=name, points_selector=query_filter
                )
            except Exception as exc:
                logger.exception(
                    "rag_document_vectors_delete_failed collection=%s document_id=%s",
                    name,
                    document_id,
                )
                raise VectorStoreError("Document vectors could not be deleted.") from exc

        logger.info(
            "rag_document_vectors_deleted collection=%s document_id=%s",
            name,
            document_id,
        )
        return 1

    # -- reads -----------------------------------------------------------

    def list_document_point_ids(self, tenant, document_id):
        name = collection_name_for(tenant)
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        query_filter = Filter(
            must=[
                FieldCondition(
                    key="tenant_id", match=MatchValue(value=tenant_key(tenant))
                ),
                FieldCondition(
                    key="document_id", match=MatchValue(value=int(document_id))
                ),
            ]
        )

        ids = []
        offset = None
        with self._lock:
            try:
                if not self._client.collection_exists(name):
                    return ids
                while True:
                    points, offset = self._client.scroll(
                        collection_name=name,
                        scroll_filter=query_filter,
                        limit=256,
                        offset=offset,
                        with_payload=False,
                        with_vectors=False,
                    )
                    ids.extend(str(point.id) for point in points)
                    if offset is None:
                        break
            except Exception as exc:
                logger.exception(
                    "rag_document_points_list_failed collection=%s document_id=%s",
                    name,
                    document_id,
                )
                raise VectorStoreError(
                    "Document vectors could not be listed."
                ) from exc
        return ids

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
        name = collection_name_for(tenant)
        vector = list(vector or [])
        if not vector:
            raise VectorStoreError("A query vector is required.")

        from qdrant_client.models import FieldCondition, Filter, MatchValue

        conditions = [
            FieldCondition(
                key="tenant_id", match=MatchValue(value=tenant_key(tenant))
            )
        ]
        if claim_id is not None:
            conditions.append(
                FieldCondition(key="claim_id", match=MatchValue(value=int(claim_id)))
            )
        if document_id is not None:
            conditions.append(
                FieldCondition(
                    key="document_id", match=MatchValue(value=int(document_id))
                )
            )
        if page_number is not None:
            conditions.append(
                FieldCondition(
                    key="page_number", match=MatchValue(value=int(page_number))
                )
            )

        with self._lock:
            try:
                if not self._client.collection_exists(name):
                    return []
                result = self._client.query_points(
                    collection_name=name,
                    query=vector,
                    limit=max(int(limit), 1),
                    query_filter=Filter(must=conditions),
                    score_threshold=score_threshold,
                    with_payload=True,
                )
            except Exception as exc:
                logger.exception("rag_vector_search_failed collection=%s", name)
                raise VectorStoreError("Vector search failed.") from exc

        return [
            SearchHit(
                id=str(point.id),
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in result.points
        ]

    def count(self, tenant, *, claim_id=None, document_id=None):
        name = collection_name_for(tenant)
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        conditions = [
            FieldCondition(
                key="tenant_id", match=MatchValue(value=tenant_key(tenant))
            )
        ]
        if claim_id is not None:
            conditions.append(
                FieldCondition(key="claim_id", match=MatchValue(value=int(claim_id)))
            )
        if document_id is not None:
            conditions.append(
                FieldCondition(
                    key="document_id", match=MatchValue(value=int(document_id))
                )
            )

        with self._lock:
            try:
                if not self._client.collection_exists(name):
                    return 0
                result = self._client.count(
                    collection_name=name,
                    count_filter=Filter(must=conditions),
                    exact=True,
                )
                return int(result.count)
            except Exception as exc:
                logger.exception("rag_vector_count_failed collection=%s", name)
                raise VectorStoreError("Vector count failed.") from exc

    def close(self):
        with self._lock:
            try:
                self._client.close()
            except Exception:  # pragma: no cover - best effort
                pass
