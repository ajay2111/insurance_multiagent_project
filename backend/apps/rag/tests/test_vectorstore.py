"""Tests for the Qdrant adapter and in-memory fallback."""

import uuid

from apps.rag.errors import VectorStoreError
from apps.rag.tests.base import RagTestBase
from apps.rag.vectorstore import (
    MemoryVectorStore,
    VectorPoint,
    collection_name_for,
    get_vector_store,
)

DIMENSION = 64


class QdrantVectorStoreTests(RagTestBase):
    def payload(self, *, tenant, claim_id=1, document_id=1, chunk_id="chunk-1", page=1):
        return {
            "tenant_id": str(tenant.id),
            "claim_id": claim_id,
            "document_id": document_id,
            "chunk_id": chunk_id,
            "page_number": page,
            "document_type": "pdf",
            "embedding_model": "local-hashing-64",
            "created_at": "2026-01-01T00:00:00+00:00",
            "text": "private chunk text",
        }

    def point(self, *, tenant, vector=None, point_id=None, **payload_kwargs):
        return VectorPoint(
            id=point_id or str(uuid.uuid4()),
            vector=vector or [1.0] + [0.0] * (DIMENSION - 1),
            payload=self.payload(tenant=tenant, **payload_kwargs),
        )

    def test_collection_is_created_idempotently(self):
        store = get_vector_store()
        name = store.ensure_collection(self.tenant, DIMENSION)

        self.assertEqual(name, collection_name_for(self.tenant))
        self.assertTrue(store.collection_exists(self.tenant))
        # Second call validates the existing dimension instead of failing.
        self.assertEqual(store.ensure_collection(self.tenant, DIMENSION), name)

    def test_dimension_mismatch_is_rejected(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)

        with self.assertRaises(VectorStoreError):
            store.ensure_collection(self.tenant, DIMENSION + 1)

    def test_upsert_requires_required_payload_fields(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        point = VectorPoint(
            id=str(uuid.uuid4()),
            vector=[1.0] + [0.0] * (DIMENSION - 1),
            payload={"tenant_id": str(self.tenant.id)},
        )
        with self.assertRaises(VectorStoreError):
            store.upsert(self.tenant, [point])

    def test_upsert_rejects_tenant_metadata_spoofing(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        point = self.point(tenant=self.other_tenant)  # wrong tenant payload

        with self.assertRaises(VectorStoreError):
            store.upsert(self.tenant, [point])

    def test_search_is_tenant_isolated(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        store.ensure_collection(self.other_tenant, DIMENSION)
        store.upsert(self.tenant, [self.point(tenant=self.tenant, chunk_id="mine")])
        store.upsert(
            self.other_tenant,
            [self.point(tenant=self.other_tenant, chunk_id="theirs")],
        )

        hits = store.search(self.tenant, [1.0] + [0.0] * (DIMENSION - 1))

        self.assertEqual([hit.payload["chunk_id"] for hit in hits], ["mine"])
        self.assertTrue(
            all(hit.payload["tenant_id"] == str(self.tenant.id) for hit in hits)
        )

    def test_metadata_filters_are_applied(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        store.upsert(
            self.tenant,
            [
                self.point(
                    tenant=self.tenant,
                    claim_id=10,
                    document_id=100,
                    chunk_id="a",
                    page=1,
                ),
                self.point(
                    tenant=self.tenant,
                    claim_id=10,
                    document_id=100,
                    chunk_id="b",
                    page=2,
                ),
                self.point(
                    tenant=self.tenant,
                    claim_id=20,
                    document_id=200,
                    chunk_id="c",
                    page=1,
                ),
            ],
        )

        vector = [1.0] + [0.0] * (DIMENSION - 1)
        by_claim = store.search(self.tenant, vector, claim_id=10)
        by_document = store.search(self.tenant, vector, document_id=100)
        by_page = store.search(self.tenant, vector, page_number=2)

        self.assertEqual({hit.payload["chunk_id"] for hit in by_claim}, {"a", "b"})
        self.assertEqual(
            {hit.payload["chunk_id"] for hit in by_document}, {"a", "b"}
        )
        self.assertEqual([hit.payload["chunk_id"] for hit in by_page], ["b"])

    def test_list_and_delete_document_vectors(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        store.upsert(
            self.tenant,
            [
                self.point(tenant=self.tenant, document_id=100, chunk_id="a"),
                self.point(tenant=self.tenant, document_id=100, chunk_id="b"),
                self.point(tenant=self.tenant, document_id=200, chunk_id="c"),
            ],
        )

        ids = store.list_document_point_ids(self.tenant, 100)
        self.assertEqual(len(ids), 2)
        self.assertEqual(store.count(self.tenant, document_id=100), 2)

        store.delete_document(self.tenant, 100)

        self.assertEqual(store.list_document_point_ids(self.tenant, 100), [])
        self.assertEqual(store.count(self.tenant, document_id=200), 1)
        self.assertEqual(store.count(self.tenant), 1)

    def test_delete_points_removes_only_requested_ids(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        first = self.point(tenant=self.tenant, document_id=100, chunk_id="a")
        second = self.point(tenant=self.tenant, document_id=100, chunk_id="b")
        store.upsert(self.tenant, [first, second])

        store.delete_points(self.tenant, [first.id])

        remaining = store.list_document_point_ids(self.tenant, 100)
        self.assertEqual(remaining, [second.id])

    def test_search_returns_score_threshold_results(self):
        store = get_vector_store()
        store.ensure_collection(self.tenant, DIMENSION)
        store.upsert(self.tenant, [self.point(tenant=self.tenant)])

        vector = [1.0] + [0.0] * (DIMENSION - 1)
        self.assertEqual(
            len(store.search(self.tenant, vector, score_threshold=0.9)), 1
        )
        self.assertEqual(
            len(store.search(self.tenant, vector, score_threshold=1.1)), 0
        )


class MemoryVectorStoreTests(RagTestBase):
    def test_memory_store_is_tenant_isolated_and_deletes(self):
        store = MemoryVectorStore()
        store.ensure_collection(self.tenant, DIMENSION)
        store.ensure_collection(self.other_tenant, DIMENSION)

        payload = {
            "tenant_id": str(self.tenant.id),
            "claim_id": 1,
            "document_id": 1,
            "chunk_id": "a",
            "page_number": 1,
            "document_type": "pdf",
            "embedding_model": "local-hashing-64",
            "created_at": "2026-01-01T00:00:00+00:00",
        }
        other_payload = dict(payload, tenant_id=str(self.other_tenant.id))
        vector = [1.0] + [0.0] * (DIMENSION - 1)

        store.upsert(
            self.tenant, [VectorPoint(id=str(uuid.uuid4()), vector=vector, payload=payload)]
        )
        store.upsert(
            self.other_tenant,
            [
                VectorPoint(
                    id=str(uuid.uuid4()), vector=vector, payload=other_payload
                )
            ],
        )

        hits = store.search(self.tenant, vector)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].payload["tenant_id"], str(self.tenant.id))

        store.delete_document(self.tenant, 1)
        self.assertEqual(store.count(self.tenant), 0)
        self.assertEqual(store.count(self.other_tenant), 1)

    def test_collection_name_requires_a_tenant(self):
        with self.assertRaises(VectorStoreError):
            collection_name_for(None)
