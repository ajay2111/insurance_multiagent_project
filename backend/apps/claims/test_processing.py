"""
Phase 6 tests: asynchronous claim-document processing.

These tests exercise the processing service directly and the Celery task via
``Task.apply()`` (eager execution, no broker required). Broker-backed
integration tests are intentionally not part of the default suite; see the
Phase 6 notes for how to run them manually.
"""

import os
import shutil
import tempfile
import uuid
from datetime import timedelta
from io import BytesIO
from unittest.mock import patch

from django.core.files.base import ContentFile
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import DatabaseError
from django.test import TestCase, override_settings
from django.utils import timezone
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from rest_framework import status
from rest_framework.test import APITestCase

from apps.accounts.models import User
from apps.tenants.models import Tenant, TenantMembership

from . import processing as processing_service
from .dispatch import (
    dispatch_document_processing,
    dispatch_pending,
    recover_stale_processing,
)
from .extraction import RetryableDocumentError
from .models import (
    Claim,
    ClaimDocument,
    ClaimDocumentPage,
    DocumentProcessingDispatch,
)
from .tasks import process_claim_document

PASSWORD = "TestPassword123!"


def make_pdf(page_texts):
    """Build a minimal, valid PDF whose pages contain extractable text."""
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)  # noqa: SLF001 - pypdf test helper

    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
        )
        page[NameObject("/Contents")] = writer._add_object(stream)  # noqa: SLF001

    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


SINGLE_PAGE_PDF = make_pdf(["Claim form page one"])
MULTI_PAGE_PDF = make_pdf(["Insured name: Example", "Incident description text"])
EMPTY_PDF = make_pdf([])
CORRUPTED_PDF = b"%PDF-1.4\nthis is not a real pdf body\n"


class ProcessingTestBase(TestCase):
    @classmethod
    def setUpClass(cls):
        cls._media_root = tempfile.mkdtemp(prefix="claims-processing-test-")
        cls._settings_override = override_settings(
            MEDIA_ROOT=cls._media_root,
            CLAIM_DOCUMENT_RETRY_BACKOFF=0,
        )
        cls._settings_override.enable()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls._settings_override.disable()
        shutil.rmtree(cls._media_root, ignore_errors=True)

    @classmethod
    def setUpTestData(cls):
        cls.tenant = Tenant.objects.create(
            name="Processing Tenant", slug="processing-tenant"
        )
        cls.other_tenant = Tenant.objects.create(
            name="Other Processing Tenant", slug="other-processing-tenant"
        )
        cls.customer = User.objects.create_user(
            email="processing-customer@example.com",
            password=PASSWORD,
            username="processing-customer",
        )
        cls.claim = Claim.objects.create(
            tenant=cls.tenant,
            customer=cls.customer,
            claim_number="CLM-PROC-1",
            claim_amount="1000.00",
        )
        cls.other_claim = Claim.objects.create(
            tenant=cls.other_tenant,
            customer=cls.customer,
            claim_number="CLM-PROC-OTHER",
            claim_amount="2000.00",
        )

    def create_document(
        self,
        content=SINGLE_PAGE_PDF,
        *,
        claim=None,
        mime_type="application/pdf",
    ):
        claim = claim or self.claim
        document = ClaimDocument(
            claim=claim,
            uploaded_by=self.customer,
            original_name="scan.pdf",
            mime_type=mime_type,
            size=len(content),
            status=ClaimDocument.Status.PENDING,
        )
        document.file.save(
            f"{uuid.uuid4().hex}.pdf", ContentFile(content), save=False
        )
        document.save()
        DocumentProcessingDispatch.objects.get_or_create(document=document)
        return document

    def run_task(self, document):
        return process_claim_document.apply(args=[document.id])


class PdfExtractionTests(ProcessingTestBase):
    def test_successful_pdf_extraction(self):
        document = self.create_document()

        result = processing_service.process_claim_document(document.id)

        self.assertEqual(result["status"], ClaimDocument.Status.COMPLETED)
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.COMPLETED)
        self.assertEqual(document.page_count, 1)
        self.assertIsNotNone(document.processing_started_at)
        self.assertIsNotNone(document.processing_completed_at)
        self.assertEqual(document.error_message, "")
        self.assertEqual(document.retry_count, 0)

        page = ClaimDocumentPage.objects.get(document=document, page_number=1)
        self.assertIn("Claim form page one", page.text)
        self.assertEqual(page.char_count, len(page.text))

    def test_multi_page_pdf_extraction_persists_each_page(self):
        document = self.create_document(MULTI_PAGE_PDF)

        processing_service.process_claim_document(document.id)

        document.refresh_from_db()
        pages = list(document.pages.order_by("page_number"))
        self.assertEqual(document.page_count, 2)
        self.assertEqual([page.page_number for page in pages], [1, 2])
        self.assertIn("Insured name", pages[0].text)
        self.assertIn("Incident description", pages[1].text)

    def test_empty_pdf_is_marked_failed(self):
        document = self.create_document(EMPTY_PDF)

        result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.FAILED)
        self.assertIn("no pages", document.error_message.lower())

    def test_corrupted_pdf_is_marked_failed(self):
        document = self.create_document(CORRUPTED_PDF)

        result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.FAILED)
        self.assertTrue(document.error_message)
        self.assertNotIn("Traceback", document.error_message)

    def test_missing_file_is_marked_failed(self):
        document = self.create_document()
        file_path = document.file.path
        os.remove(file_path)

        result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.FAILED)
        self.assertIn("missing", document.error_message.lower())

    def test_unsupported_mime_type_is_marked_failed_without_processing(self):
        document = self.create_document(mime_type="application/msword")

        result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.FAILED)
        self.assertIn("unsupported", document.error_message.lower())
        self.assertFalse(document.pages.exists())


class CeleryTaskTests(ProcessingTestBase):
    def test_task_executes_and_completes_document(self):
        document = self.create_document()

        result = self.run_task(document)

        self.assertEqual(result.state, "SUCCESS")
        self.assertEqual(result.result["status"], ClaimDocument.Status.COMPLETED)
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.COMPLETED)

    def test_retryable_failure_retries_then_succeeds(self):
        document = self.create_document(MULTI_PAGE_PDF)
        calls = {"count": 0}
        real_extract = processing_service.extract_document

        def flaky_extract(file_path, mime_type):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RetryableDocumentError("Temporary parser failure.")
            return real_extract(file_path, mime_type)

        with patch(
            "apps.claims.processing.extract_document", side_effect=flaky_extract
        ):
            result = self.run_task(document)

        self.assertEqual(result.result["status"], ClaimDocument.Status.COMPLETED)
        self.assertEqual(calls["count"], 2)
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.COMPLETED)
        self.assertEqual(document.retry_count, 1)
        self.assertEqual(document.page_count, 2)

    def test_max_retries_marks_document_failed(self):
        document = self.create_document()

        with patch(
            "apps.claims.processing.extract_document",
            side_effect=RetryableDocumentError("Temporary outage."),
        ) as mocked:
            result = self.run_task(document)

        self.assertEqual(result.result["status"], "FAILED")
        # Initial attempt + configured maximum retries.
        expected_calls = 1 + process_claim_document.max_retries
        self.assertEqual(mocked.call_count, expected_calls)
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.FAILED)
        self.assertEqual(document.retry_count, process_claim_document.max_retries)
        self.assertEqual(document.error_message, "Temporary outage.")
        self.assertIsNotNone(document.processing_completed_at)

    def test_duplicate_delivery_does_not_reprocess_completed_document(self):
        document = self.create_document(MULTI_PAGE_PDF)

        first = self.run_task(document)
        self.assertEqual(first.result["status"], ClaimDocument.Status.COMPLETED)

        with patch("apps.claims.processing.extract_document") as extractor:
            second = self.run_task(document)

        self.assertEqual(second.result["status"], "SKIPPED")
        self.assertEqual(
            second.result["current_status"], ClaimDocument.Status.COMPLETED
        )
        extractor.assert_not_called()
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.COMPLETED)
        self.assertEqual(document.page_count, 2)
        self.assertEqual(document.pages.count(), 2)
        self.assertEqual(document.retry_count, 0)

    def test_database_failure_resets_document_for_retry(self):
        document = self.create_document()

        with patch(
            "apps.claims.processing._persist_extraction",
            side_effect=DatabaseError("database is unavailable"),
        ):
            with self.assertRaises(RetryableDocumentError):
                processing_service.process_claim_document(document.id)

        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.PENDING)
        self.assertEqual(
            document.error_message,
            processing_service.UNEXPECTED_ERROR_MESSAGE,
        )

    def test_processing_resolves_tenant_from_database_not_task_input(self):
        document = self.create_document()
        other_document = self.create_document(
            MULTI_PAGE_PDF, claim=self.other_claim
        )

        self.run_task(document)

        document.refresh_from_db()
        other_document.refresh_from_db()
        self.assertEqual(document.claim.tenant, self.tenant)
        self.assertEqual(document.status, ClaimDocument.Status.COMPLETED)
        # The task for tenant A must not touch tenant B's document.
        self.assertEqual(other_document.status, ClaimDocument.Status.PENDING)
        self.assertFalse(other_document.pages.exists())


class DispatchReliabilityTests(ProcessingTestBase):
    def test_broker_failure_leaves_outbox_pending_then_sweeper_republishes(self):
        document = self.create_document()

        with patch(
            "apps.claims.tasks.process_claim_document.delay",
            side_effect=RuntimeError("broker unavailable"),
        ):
            self.assertFalse(dispatch_document_processing(document.id))

        dispatch = DocumentProcessingDispatch.objects.get(document=document)
        self.assertEqual(dispatch.status, DocumentProcessingDispatch.Status.PENDING)
        self.assertEqual(dispatch.attempts, 1)
        self.assertTrue(dispatch.last_error)

        with patch(
            "apps.claims.tasks.process_claim_document.delay", return_value=None
        ) as publish:
            result = dispatch_pending()

        self.assertEqual(result, {"attempted": 1, "dispatched": 1})
        publish.assert_called_once_with(document.id)
        dispatch.refresh_from_db()
        self.assertEqual(
            dispatch.status, DocumentProcessingDispatch.Status.DISPATCHED
        )
        self.assertEqual(dispatch.attempts, 2)

    def test_stale_processing_document_is_recovered_and_republished(self):
        document = self.create_document()
        document.status = ClaimDocument.Status.PROCESSING
        document.processing_started_at = timezone.now() - timedelta(hours=1)
        document.save(
            update_fields=["status", "processing_started_at", "updated_at"]
        )
        DocumentProcessingDispatch.objects.filter(document=document).update(
            status=DocumentProcessingDispatch.Status.DISPATCHED
        )

        result = recover_stale_processing()

        self.assertEqual(
            result, {"candidates": 1, "recovered": 1, "failed": 0}
        )
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.PENDING)
        self.assertIsNone(document.processing_started_at)
        self.assertEqual(document.retry_count, 1)
        self.assertIn("timed out", document.error_message.lower())
        dispatch = DocumentProcessingDispatch.objects.get(document=document)
        self.assertEqual(dispatch.status, DocumentProcessingDispatch.Status.PENDING)

        with patch(
            "apps.claims.tasks.process_claim_document.delay", return_value=None
        ) as publish:
            dispatch_pending()

        publish.assert_called_once_with(document.id)

    def test_recent_processing_document_is_not_recovered(self):
        document = self.create_document()
        document.status = ClaimDocument.Status.PROCESSING
        document.processing_started_at = timezone.now()
        document.save(
            update_fields=["status", "processing_started_at", "updated_at"]
        )

        result = recover_stale_processing()

        self.assertEqual(result, {"candidates": 0, "recovered": 0, "failed": 0})
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.PROCESSING)

    def test_stale_processing_exhausts_max_retries(self):
        document = self.create_document()
        document.status = ClaimDocument.Status.PROCESSING
        document.processing_started_at = timezone.now() - timedelta(hours=1)
        document.retry_count = 3
        document.save(
            update_fields=[
                "status",
                "processing_started_at",
                "retry_count",
                "updated_at",
            ]
        )
        DocumentProcessingDispatch.objects.filter(document=document).update(
            status=DocumentProcessingDispatch.Status.PENDING
        )

        result = recover_stale_processing()

        self.assertEqual(
            result, {"candidates": 1, "recovered": 0, "failed": 1}
        )
        document.refresh_from_db()
        self.assertEqual(document.status, ClaimDocument.Status.FAILED)
        self.assertIn("maximum", document.error_message.lower())
        dispatch = DocumentProcessingDispatch.objects.get(document=document)
        self.assertEqual(
            dispatch.status, DocumentProcessingDispatch.Status.DISPATCHED
        )


class DocumentStatusAPITests(APITestCase):
    @classmethod
    def setUpClass(cls):
        cls._media_root = tempfile.mkdtemp(prefix="claims-status-test-")
        cls._settings_override = override_settings(MEDIA_ROOT=cls._media_root)
        cls._settings_override.enable()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls._settings_override.disable()
        shutil.rmtree(cls._media_root, ignore_errors=True)

    @classmethod
    def setUpTestData(cls):
        cls.tenant = Tenant.objects.create(
            name="Status Tenant", slug="status-tenant"
        )
        cls.other_tenant = Tenant.objects.create(
            name="Other Status Tenant", slug="other-status-tenant"
        )
        cls.customer = User.objects.create_user(
            email="status-customer@example.com",
            password=PASSWORD,
            username="status-customer",
        )
        cls.other_customer = User.objects.create_user(
            email="status-other@example.com",
            password=PASSWORD,
            username="status-other",
        )
        cls.auditor = User.objects.create_user(
            email="status-auditor@example.com",
            password=PASSWORD,
            username="status-auditor",
        )
        TenantMembership.objects.create(
            user=cls.customer,
            tenant=cls.tenant,
            role=TenantMembership.Role.CUSTOMER,
        )
        TenantMembership.objects.create(
            user=cls.other_customer,
            tenant=cls.tenant,
            role=TenantMembership.Role.CUSTOMER,
        )
        TenantMembership.objects.create(
            user=cls.auditor,
            tenant=cls.tenant,
            role=TenantMembership.Role.AUDITOR,
        )
        cls.claim = Claim.objects.create(
            tenant=cls.tenant,
            customer=cls.customer,
            claim_number="CLM-STATUS-1",
            claim_amount="500.00",
        )
        cls.other_customers_claim = Claim.objects.create(
            tenant=cls.tenant,
            customer=cls.other_customer,
            claim_number="CLM-STATUS-2",
            claim_amount="700.00",
        )
        cls.other_tenant_claim = Claim.objects.create(
            tenant=cls.other_tenant,
            customer=cls.other_customer,
            claim_number="CLM-STATUS-B",
            claim_amount="900.00",
        )

    def create_document(self, claim, content=SINGLE_PAGE_PDF):
        document = ClaimDocument(
            claim=claim,
            uploaded_by=self.customer,
            original_name="scan.pdf",
            mime_type="application/pdf",
            size=len(content),
            status=ClaimDocument.Status.PENDING,
        )
        document.file.save(
            f"{uuid.uuid4().hex}.pdf", ContentFile(content), save=False
        )
        document.save()
        DocumentProcessingDispatch.objects.get_or_create(document=document)
        return document

    def authenticate(self, user, tenant):
        response = self.client.post(
            "/api/auth/login/",
            {"email": user.email, "password": PASSWORD},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.client.credentials(
            HTTP_AUTHORIZATION=f"Bearer {response.data['access']}",
            HTTP_X_TENANT_ID=str(tenant.id),
        )

    def status_url(self, claim, document):
        return (
            f"/api/claims/{claim.id}/documents/{document.id}/status/"
        )

    def _upload_file(self):
        return SimpleUploadedFile(
            "scan.pdf", SINGLE_PAGE_PDF, content_type="application/pdf"
        )

    def test_status_endpoint_returns_sanitized_status(self):
        document = self.create_document(self.claim)
        processing_service.mark_document_failed(document.id, "Unreadable document.")
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(self.status_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["id"], document.id)
        self.assertEqual(response.data["status"], ClaimDocument.Status.FAILED)
        self.assertEqual(response.data["retry_count"], 0)
        self.assertEqual(response.data["error"], "Unreadable document.")
        self.assertIn("uploaded_at", response.data)
        self.assertIn("processing_completed_at", response.data)
        self.assertNotIn("file", response.data)
        self.assertNotIn(self._media_root, str(response.data))

    def test_status_endpoint_strips_filesystem_paths_from_errors(self):
        document = self.create_document(self.claim)
        processing_service.mark_document_failed(
            document.id, r"Extraction failed at C:\private\claim.pdf detail"
        )
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(self.status_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("[path]", response.data["error"])
        self.assertNotIn("C:\\", response.data["error"])
        self.assertNotIn(self._media_root, response.data["error"])

    def test_status_endpoint_requires_authentication(self):
        document = self.create_document(self.claim)

        response = self.client.get(self.status_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_customer_cannot_read_other_customers_document_status(self):
        document = self.create_document(self.other_customers_claim)
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(
            self.status_url(self.other_customers_claim, document)
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_document_status_is_tenant_isolated(self):
        document = self.create_document(self.other_tenant_claim)
        self.authenticate(self.customer, self.tenant)

        response = self.client.get(
            self.status_url(self.other_tenant_claim, document)
        )

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_document_must_belong_to_the_claim_in_the_url(self):
        document = self.create_document(self.other_customers_claim)
        self.authenticate(self.customer, self.tenant)

        # Own claim is visible, but the document belongs to another claim.
        response = self.client.get(self.status_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_auditor_can_read_processing_status(self):
        document = self.create_document(self.claim)
        self.authenticate(self.auditor, self.tenant)

        response = self.client.get(self.status_url(self.claim, document))

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["status"], ClaimDocument.Status.PENDING)

    def test_upload_schedules_dispatch_only_after_transaction_commit(self):
        self.authenticate(self.customer, self.tenant)

        with patch(
            "apps.claims.dispatch.dispatch_document_processing"
        ) as dispatch_mock:
            with self.captureOnCommitCallbacks(execute=False) as callbacks:
                response = self.client.post(
                    f"/api/claims/{self.claim.id}/documents/",
                    {
                        "file": self._upload_file(),
                    },
                    format="multipart",
                )
                self.assertEqual(response.status_code, status.HTTP_201_CREATED)
                # The request must not publish before its DB transaction commits.
                self.assertFalse(dispatch_mock.called)

            document = ClaimDocument.objects.get(pk=response.data["id"])
            self.assertTrue(
                DocumentProcessingDispatch.objects.filter(
                    document=document
                ).exists()
            )
            self.assertFalse(dispatch_mock.called)

            self.assertEqual(len(callbacks), 1)
            for callback in callbacks:
                callback()

        dispatch_mock.assert_called_once_with(document.id)
