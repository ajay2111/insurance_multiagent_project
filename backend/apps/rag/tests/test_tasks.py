"""Tests for Celery ingestion tasks, retries and idempotency."""

from unittest.mock import patch

from apps.rag.errors import EmbeddingError
from apps.rag.models import DocumentChunk, DocumentIngestion
from apps.rag.tasks import ingest_document
from apps.rag.tests.base import RagTestBase

LONG_TEXT = "Policy coverage and claim details for the insured vehicle. " * 20


class IngestionTaskTests(RagTestBase):
    def run_task(self, document, force=False):
        return ingest_document.apply(
            args=[document.id], kwargs={"force": force}
        )

    def ingestion(self, document):
        return DocumentIngestion.objects.get(document=document)

    def test_task_executes_and_completes_document(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])

        result = self.run_task(document)

        self.assertEqual(result.state, "SUCCESS")
        self.assertEqual(result.result["status"], DocumentIngestion.Status.COMPLETED)
        self.assertEqual(
            self.ingestion(document).status, DocumentIngestion.Status.COMPLETED
        )

    def test_permanent_failure_marks_ingestion_failed(self):
        document = self.create_document(pages=[(1, "   ")])

        result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        self.assertFalse(result.result["retryable"])
        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.FAILED)
        self.assertNotIn("Traceback", ingestion.error_message)

    def test_retryable_failure_retries_then_succeeds(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        provider = __import__(
            "apps.rag.services", fromlist=["get_embedding_provider"]
        ).get_embedding_provider()
        real_embed = provider.embed_documents
        calls = {"count": 0}

        def flaky(texts):
            calls["count"] += 1
            if calls["count"] == 1:
                raise EmbeddingError("temporary embedding outage")
            return real_embed(texts)

        with patch.object(provider, "embed_documents", side_effect=flaky):
            result = self.run_task(document)

        self.assertEqual(result.result["status"], DocumentIngestion.Status.COMPLETED)
        self.assertEqual(calls["count"], 2)
        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.COMPLETED)
        self.assertEqual(ingestion.retry_count, 1)

    def test_max_retries_marks_ingestion_failed(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        provider = __import__(
            "apps.rag.services", fromlist=["get_embedding_provider"]
        ).get_embedding_provider()

        with patch.object(
            provider,
            "embed_documents",
            side_effect=EmbeddingError("persistent outage"),
        ) as embed:
            result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        # max retries (2) + the initial attempt.
        self.assertEqual(embed.call_count, 3)
        ingestion = self.ingestion(document)
        self.assertEqual(ingestion.status, DocumentIngestion.Status.FAILED)
        self.assertEqual(ingestion.retry_count, 3)

    def test_duplicate_delivery_skips_completed_document(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        first = self.run_task(document)
        self.assertEqual(first.result["status"], DocumentIngestion.Status.COMPLETED)

        with patch(
            "apps.rag.services.get_embedding_provider"
        ) as provider_factory:
            second = self.run_task(document)

        self.assertEqual(second.result["status"], "SKIPPED")
        self.assertEqual(
            DocumentChunk.objects.filter(document=document).count(),
            first.result["chunks"],
        )
        provider_factory.assert_not_called()
