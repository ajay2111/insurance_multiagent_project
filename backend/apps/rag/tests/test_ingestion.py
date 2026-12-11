"""Tests for the ingestion service, re-indexing and reconciliation semantics."""

from unittest.mock import patch

from django.db import DatabaseError

from apps.claims.models import ClaimDocumentPage
from apps.rag import services
from apps.rag.dispatch import dispatch_pending_ingestions, schedule_document_ingestion
from apps.rag.errors import (
    EmbeddingError,
    PermanentIngestionError,
    RetryableIngestionError,
    VectorStoreError,
)
from apps.rag.models import (
    DocumentChunk,
    DocumentIngestion,
    IngestionDispatch,
)
from apps.rag.tests.base import RagTestBase
from apps.rag.vectorstore import get_vector_store

LONG_TEXT = "Policy coverage and claim details for the insured vehicle. " * 20


class IngestionServiceTests(RagTestBase):
    def ingest(self, document, force=False):
        return services.ingest_document(document.id, force=force)

    def ingestion(self, document):
        return DocumentIngestion.objects.get(document=document)

    def test_successful_ingestion_persists_chunks_and_vectors(self):
        document = self.create_document(pages=[(1, LONG_TEXT), (2, LONG_TEXT)])

        result = self.ingest(document)

        self.assertEqual(result["status"], DocumentIngestion.Status.COMPLETED)
        self.assertGreater(result["chunks"], 1)

        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.COMPLETED)
        self.assertEqual(ingestion.tenant_id, self.tenant.id)
        self.assertEqual(ingestion.chunk_count, result["chunks"])
        self.assertEqual(ingestion.page_count, 2)
        self.assertEqual(ingestion.embedding_model, "local-hashing-64")
        self.assertEqual(ingestion.embedding_dimension, 64)
        self.assertTrue(ingestion.collection_name.startswith("rag_"))
        self.assertEqual(len(ingestion.content_checksum), 64)

        chunks = DocumentChunk.objects.filter(document=document)
        self.assertEqual(chunks.count(), result["chunks"])
        self.assertEqual(
            get_vector_store().count(self.tenant, document_id=document.id),
            result["chunks"],
        )

    def test_chunks_keep_source_page_numbers(self):
        document = self.create_document(
            pages=[(1, "Page one wording. " * 15), (3, "Page three wording. " * 15)]
        )

        self.ingest(document)

        page_numbers = set(
            DocumentChunk.objects.filter(document=document).values_list(
                "page_number", flat=True
            )
        )
        self.assertEqual(page_numbers, {1, 3})

    def test_vector_payload_contains_required_metadata(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        self.ingest(document)

        vector = services.get_embedding_provider().embed_query("policy")
        hits = get_vector_store().search(self.tenant, vector)

        self.assertTrue(hits)
        payload = hits[0].payload
        for field in (
            "tenant_id",
            "claim_id",
            "document_id",
            "chunk_id",
            "page_number",
            "document_type",
            "embedding_model",
            "created_at",
        ):
            self.assertIn(field, payload)
        self.assertEqual(payload["tenant_id"], str(self.tenant.id))
        self.assertEqual(payload["document_id"], document.id)
        self.assertEqual(payload["claim_id"], self.claim.id)

    def test_empty_document_fails_permanently(self):
        document = self.create_document(pages=[(1, "   \n\t ")])

        with self.assertRaises(PermanentIngestionError):
            self.ingest(document)

        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.FAILED)
        self.assertIn("no extractable text", ingestion.error_message.lower())
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 0)

    def test_unsupported_mime_type_fails_permanently(self):
        document = self.create_document(
            pages=[(1, LONG_TEXT)], mime_type="application/msword"
        )

        with self.assertRaises(PermanentIngestionError):
            self.ingest(document)

        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.FAILED)
        self.assertIn("unsupported", ingestion.error_message.lower())

    def test_document_must_be_processed_first(self):
        document = self.create_document(
            pages=[(1, LONG_TEXT)], status="PENDING"
        )

        result = self.ingest(document)

        self.assertEqual(result["status"], "SKIPPED")
        self.assertEqual(result["reason"], "document_not_completed")
        self.assertFalse(DocumentIngestion.objects.filter(document=document).exists())

    def test_missing_document_returns_missing(self):
        result = services.ingest_document(999999)
        self.assertEqual(result["status"], "MISSING")

    def test_duplicate_ingestion_is_idempotent(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        first = self.ingest(document)
        first_ids = set(
            DocumentChunk.objects.filter(document=document).values_list(
                "chunk_id", flat=True
            )
        )

        second = self.ingest(document)

        self.assertEqual(first["chunks"], second["chunks"])
        self.assertEqual(second["status"], "SKIPPED")
        self.assertEqual(
            set(
                DocumentChunk.objects.filter(document=document).values_list(
                    "chunk_id", flat=True
                )
            ),
            first_ids,
        )
        self.assertEqual(
            get_vector_store().count(self.tenant, document_id=document.id),
            first["chunks"],
        )

    def test_chunk_ids_are_stable_across_reindex(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        self.ingest(document)
        before = sorted(
            DocumentChunk.objects.filter(document=document).values_list(
                "chunk_id", flat=True
            )
        )

        self.ingest(document, force=True)

        after = sorted(
            DocumentChunk.objects.filter(document=document).values_list(
                "chunk_id", flat=True
            )
        )
        self.assertEqual(before, after)
        self.assertEqual(
            get_vector_store().count(self.tenant, document_id=document.id),
            len(after),
        )

    def test_force_reindex_replaces_changed_content_vectors(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        first = self.ingest(document)
        old_ids = set(
            DocumentChunk.objects.filter(document=document).values_list(
                "chunk_id", flat=True
            )
        )

        ClaimDocumentPage.objects.filter(document=document).update(
            text="Completely different revised policy wording. " * 20
        )
        second = self.ingest(document, force=True)

        self.assertEqual(second["status"], DocumentIngestion.Status.COMPLETED)
        new_ids = set(
            DocumentChunk.objects.filter(document=document).values_list(
                "chunk_id", flat=True
            )
        )
        self.assertNotEqual(old_ids, new_ids)
        self.assertEqual(
            get_vector_store().count(self.tenant, document_id=document.id),
            second["chunks"],
        )
        self.assertNotEqual(first["chunks"], 0)

    def test_embedding_failure_marks_retryable_and_pending(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        provider = services.get_embedding_provider()

        with patch.object(
            provider, "embed_documents", side_effect=EmbeddingError("down")
        ):
            with self.assertRaises(RetryableIngestionError):
                self.ingest(document)

        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.PENDING)
        self.assertEqual(ingestion.retry_count, 1)
        self.assertIn("down", ingestion.error_message)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 0)
        dispatch = IngestionDispatch.objects.get(document=document)
        self.assertEqual(dispatch.status, IngestionDispatch.Status.PENDING)

    def test_vector_store_failure_marks_retryable(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        store = get_vector_store()

        with patch.object(store, "upsert", side_effect=VectorStoreError("down")):
            with self.assertRaises(RetryableIngestionError):
                self.ingest(document)

        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.PENDING)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 0)

    def test_database_failure_after_vectors_is_retryable(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])

        with patch.object(
            services, "_mark_completed", side_effect=DatabaseError("db down")
        ):
            with self.assertRaises(RetryableIngestionError):
                self.ingest(document)

        self.assertEqual(
            self.ingestion(document).status, DocumentIngestion.Status.PENDING
        )

        # A retry reuses the vectors and completes the relational state.
        result = self.ingest(document)
        self.assertEqual(result["status"], DocumentIngestion.Status.COMPLETED)
        self.assertEqual(
            DocumentChunk.objects.filter(document=document).count(),
            result["chunks"],
        )

    def test_partial_failure_preserves_previous_chunks_until_retry(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        first = self.ingest(document)
        store = get_vector_store()

        ClaimDocumentPage.objects.filter(document=document).update(
            text="Revised wording that will fail mid re-index. " * 20
        )
        with patch.object(store, "upsert", side_effect=VectorStoreError("down")):
            with self.assertRaises(RetryableIngestionError):
                self.ingest(document, force=True)

        # Existing relational chunks were not deleted by the failed attempt.
        self.assertEqual(
            DocumentChunk.objects.filter(document=document).count(),
            first["chunks"],
        )
        self.assertEqual(
            self.ingestion(document).status, DocumentIngestion.Status.PENDING
        )

        result = self.ingest(document, force=True)
        self.assertEqual(result["status"], DocumentIngestion.Status.COMPLETED)

    def test_purge_removes_vectors_and_chunks(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        IngestionDispatch.objects.get_or_create(document=document)
        self.ingest(document)

        result = services.purge_document_ingestion(document.id)

        self.assertEqual(result["status"], "PURGED")
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 0)
        self.assertEqual(
            get_vector_store().count(self.tenant, document_id=document.id), 0
        )
        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.PENDING)
        self.assertEqual(ingestion.chunk_count, 0)
        self.assertEqual(
            IngestionDispatch.objects.get(document=document).status,
            IngestionDispatch.Status.DISPATCHED,
        )

    def test_semantic_search_is_tenant_scoped(self):
        own = self.create_document(pages=[(1, "Own tenant policy wording. " * 20)])
        other = self.create_document(
            claim=self.other_claim,
            pages=[(1, "Other tenant policy wording. " * 20)],
        )
        self.ingest(own)
        self.ingest(other)

        own_hits = services.semantic_search(self.tenant, "policy wording")
        other_hits = services.semantic_search(self.other_tenant, "policy wording")

        self.assertTrue(own_hits)
        self.assertTrue(other_hits)
        self.assertTrue(
            all(
                hit.payload["tenant_id"] == str(self.tenant.id)
                for hit in own_hits
            )
        )
        self.assertTrue(
            all(
                hit.payload["tenant_id"] == str(self.other_tenant.id)
                for hit in other_hits
            )
        )
        self.assertTrue(
            all(hit.payload["document_id"] == own.id for hit in own_hits)
        )

    def test_schedule_creates_outbox_rows_and_dispatches_after_commit(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])

        with patch(
            "apps.rag.dispatch.dispatch_ingestion_processing"
        ) as publish:
            with self.captureOnCommitCallbacks(execute=False) as callbacks:
                schedule_document_ingestion(document)
                self.assertFalse(publish.called)

            self.assertTrue(
                DocumentIngestion.objects.filter(document=document).exists()
            )
            self.assertTrue(
                IngestionDispatch.objects.filter(document=document).exists()
            )
            self.assertEqual(len(callbacks), 1)
            for callback in callbacks:
                callback()

        publish.assert_called_once_with(document.id, force=False)

    def test_dispatch_sweeper_publishes_pending_rows(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        schedule_document_ingestion(document)
        IngestionDispatch.objects.filter(document=document).update(
            status=IngestionDispatch.Status.PENDING
        )
        DocumentIngestion.objects.filter(document=document).update(
            status=DocumentIngestion.Status.PENDING
        )

        with patch(
            "apps.rag.tasks.ingest_document.delay", return_value=None
        ) as publish:
            result = dispatch_pending_ingestions()

        self.assertEqual(result["candidates"], 1)
        publish.assert_called_once_with(document.id, force=False)
        self.assertEqual(
            IngestionDispatch.objects.get(document=document).status,
            IngestionDispatch.Status.DISPATCHED,
        )
