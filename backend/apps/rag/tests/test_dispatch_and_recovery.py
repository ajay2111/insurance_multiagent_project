"""Tests for outbox sweeps, reconciliation, stale recovery and publish failures."""

from datetime import timedelta
from unittest.mock import patch

from django.utils import timezone

from apps.rag.dispatch import (
    DISPATCH_ERROR_MESSAGE,
    STALE_INGESTION_FAILED_MESSAGE,
    dispatch_ingestion_processing,
    dispatch_pending_ingestions,
    reconcile_completed_documents,
    recover_stale_ingestions,
    schedule_document_ingestion,
)
from apps.rag.models import DocumentIngestion, IngestionDispatch
from apps.rag.tests.base import RagTestBase

LONG_TEXT = "Policy coverage and claim details for the insured vehicle. " * 20


class DispatchAndRecoveryTests(RagTestBase):
    def ingestion(self, document):
        return DocumentIngestion.objects.get(document=document)

    def test_reconcile_creates_ingestion_for_completed_document(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        self.assertFalse(DocumentIngestion.objects.filter(document=document).exists())

        result = reconcile_completed_documents()

        self.assertGreaterEqual(result["created"], 1)
        self.assertTrue(DocumentIngestion.objects.filter(document=document).exists())
        self.assertTrue(IngestionDispatch.objects.filter(document=document).exists())

    def test_reconcile_recreates_missing_dispatch(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        DocumentIngestion.objects.create(
            document=document,
            tenant=self.tenant,
            status=DocumentIngestion.Status.PENDING,
        )

        reconcile_completed_documents()

        self.assertTrue(IngestionDispatch.objects.filter(document=document).exists())

    def test_stale_processing_is_recovered_and_republished(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        schedule_document_ingestion(document)
        DocumentIngestion.objects.filter(document=document).update(
            status=DocumentIngestion.Status.PROCESSING,
            started_at=timezone.now() - timedelta(hours=2),
            retry_count=0,
        )
        IngestionDispatch.objects.filter(document=document).update(
            status=IngestionDispatch.Status.DISPATCHED
        )

        result = recover_stale_ingestions()

        self.assertEqual(result, {"candidates": 1, "recovered": 1, "failed": 0})
        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.PENDING)
        self.assertEqual(ingestion.retry_count, 1)
        self.assertIn("timed out", ingestion.error_message.lower())
        self.assertEqual(
            IngestionDispatch.objects.get(document=document).status,
            IngestionDispatch.Status.PENDING,
        )

        with patch(
            "apps.rag.tasks.ingest_document.delay", return_value=None
        ) as publish:
            dispatch_pending_ingestions()

        publish.assert_called_once_with(document.id, force=False)

    def test_stale_processing_exhausts_retry_budget(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        schedule_document_ingestion(document)
        DocumentIngestion.objects.filter(document=document).update(
            status=DocumentIngestion.Status.PROCESSING,
            started_at=timezone.now() - timedelta(hours=2),
            retry_count=2,
        )
        IngestionDispatch.objects.filter(document=document).update(
            status=IngestionDispatch.Status.PENDING
        )

        result = recover_stale_ingestions()

        self.assertEqual(result, {"candidates": 1, "recovered": 0, "failed": 1})
        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.FAILED)
        self.assertEqual(
            ingestion.error_message, STALE_INGESTION_FAILED_MESSAGE
        )
        self.assertEqual(
            IngestionDispatch.objects.get(document=document).status,
            IngestionDispatch.Status.DISPATCHED,
        )

    def test_recent_processing_is_not_recovered(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        schedule_document_ingestion(document)
        DocumentIngestion.objects.filter(document=document).update(
            status=DocumentIngestion.Status.PROCESSING,
            started_at=timezone.now(),
        )

        result = recover_stale_ingestions()

        self.assertEqual(result, {"candidates": 0, "recovered": 0, "failed": 0})
        self.assertEqual(
            self.ingestion(document).status, DocumentIngestion.Status.PROCESSING
        )

    def test_publish_failure_leaves_outbox_pending(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        schedule_document_ingestion(document)

        with patch(
            "apps.rag.tasks.ingest_document.delay",
            side_effect=RuntimeError("broker down"),
        ):
            published = dispatch_ingestion_processing(document.id)

        self.assertFalse(published)
        dispatch = IngestionDispatch.objects.get(document=document)
        self.assertEqual(dispatch.status, IngestionDispatch.Status.PENDING)
        self.assertEqual(dispatch.attempts, 1)
        self.assertEqual(dispatch.last_error, DISPATCH_ERROR_MESSAGE)

    def test_sweeper_skips_completed_ingestion_without_publishing(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        DocumentIngestion.objects.create(
            document=document,
            tenant=self.tenant,
            status=DocumentIngestion.Status.COMPLETED,
        )
        IngestionDispatch.objects.create(
            document=document, status=IngestionDispatch.Status.PENDING
        )

        with patch(
            "apps.rag.tasks.ingest_document.delay", return_value=None
        ) as publish:
            result = dispatch_pending_ingestions()

        self.assertEqual(result, {"candidates": 1, "published": 0})
        publish.assert_not_called()
        self.assertEqual(
            IngestionDispatch.objects.get(document=document).status,
            IngestionDispatch.Status.DISPATCHED,
        )

    def test_force_dispatch_publishes_even_when_dispatched(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        schedule_document_ingestion(document)
        IngestionDispatch.objects.filter(document=document).update(
            status=IngestionDispatch.Status.DISPATCHED
        )

        with patch(
            "apps.rag.tasks.ingest_document.delay", return_value=None
        ) as publish:
            published = dispatch_ingestion_processing(document.id, force=True)

        self.assertTrue(published)
        publish.assert_called_once_with(document.id, force=True)
