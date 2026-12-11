"""API tests for ingestion status, re-index and purge endpoints."""

from unittest.mock import patch

from rest_framework import status

from apps.accounts.models import User
from apps.claims.models import Claim
from apps.rag import services
from apps.rag.models import DocumentChunk, DocumentIngestion, IngestionDispatch
from apps.rag.tests.base import PASSWORD, RagTestBase
from apps.rag.vectorstore import get_vector_store
from apps.tenants.models import TenantMembership

LONG_TEXT = "Policy coverage and claim details for the insured vehicle. " * 20


class IngestionAPITests(RagTestBase):
    def make_ingestion(self, document, **overrides):
        values = {
            "document": document,
            "tenant": self.tenant,
            "status": DocumentIngestion.Status.COMPLETED,
            "chunk_count": 2,
            "page_count": 1,
            "embedding_model": "local-hashing-64",
            "embedding_dimension": 64,
        }
        values.update(overrides)
        return DocumentIngestion.objects.create(**values)

    def test_customer_can_read_own_ingestion_status(self):
        document = self.create_document()
        self.make_ingestion(document)
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(self.ingestion_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["status"], DocumentIngestion.Status.COMPLETED)
        self.assertEqual(response.data["chunk_count"], 2)
        self.assertNotIn("text", response.data)
        self.assertNotIn("collection_name", response.data)
        self.assertNotIn("content_checksum", response.data)

    def test_status_requires_authentication(self):
        document = self.create_document()
        self.make_ingestion(document)

        response = self.client.get(self.ingestion_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_status_is_tenant_isolated(self):
        document = self.create_document(claim=self.other_claim)
        self.make_ingestion(document)
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(
            self.ingestion_url(self.other_claim, document)
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_customer_cannot_read_another_customers_ingestion(self):
        other_user = User.objects.create_user(
            email="other-same-tenant@example.com",
            username="other-same-tenant",
            password=PASSWORD,
        )
        TenantMembership.objects.create(
            user=other_user,
            tenant=self.tenant,
            role=TenantMembership.Role.CUSTOMER,
        )
        other_claim = Claim.objects.create(
            tenant=self.tenant,
            customer=other_user,
            claim_number="CLM-RAG-OTHER-CUSTOMER",
            claim_amount="500.00",
        )
        document = self.create_document(claim=other_claim)
        self.make_ingestion(document)
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(
            self.ingestion_url(other_claim, document)
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_status_returns_404_before_ingestion_starts(self):
        document = self.create_document()
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(self.ingestion_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_auditor_can_read_status(self):
        document = self.create_document()
        self.make_ingestion(document)
        self.authenticate(self.auditor, self.tenant)

        response = self.client.get(self.ingestion_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_customer_cannot_reindex(self):
        document = self.create_document()
        self.authenticate(self.customer, self.tenant)

        response = self.client.post(self.reindex_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_underwriter_can_reindex_and_dispatch_after_commit(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        self.authenticate(self.underwriter, self.tenant)

        with patch(
            "apps.rag.tasks.ingest_document.delay", return_value=None
        ) as publish:
            with self.captureOnCommitCallbacks(execute=True):
                response = self.client.post(
                    self.reindex_url(self.claim, document)
                )

        self.assertEqual(response.status_code, status.HTTP_202_ACCEPTED)
        self.assertEqual(response.data["status"], DocumentIngestion.Status.PENDING)
        publish.assert_called_once_with(document.id, force=True)

    def test_reindex_requires_a_processed_document(self):
        document = self.create_document(status="PENDING")
        self.authenticate(self.underwriter, self.tenant)

        response = self.client.post(self.reindex_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_underwriter_cannot_purge_ingestion(self):
        document = self.create_document()
        self.make_ingestion(document)
        self.authenticate(self.underwriter, self.tenant)

        response = self.client.delete(self.ingestion_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_admin_can_purge_ingestion(self):
        document = self.create_document(pages=[(1, LONG_TEXT)])
        services.ingest_document(document.id)
        self.assertTrue(
            get_vector_store().count(self.tenant, document_id=document.id) > 0
        )
        self.authenticate(self.admin, self.tenant)

        response = self.client.delete(self.ingestion_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertEqual(DocumentChunk.objects.filter(document=document).count(), 0)
        self.assertEqual(
            get_vector_store().count(self.tenant, document_id=document.id), 0
        )
        self.assertEqual(
            DocumentIngestion.objects.get(document=document).status,
            DocumentIngestion.Status.PENDING,
        )
        self.assertEqual(
            IngestionDispatch.objects.get(document=document).status,
            IngestionDispatch.Status.DISPATCHED,
        )
