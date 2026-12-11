"""Shared fixtures for Phase 7 RAG ingestion tests."""

import shutil
import tempfile
import uuid

from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from apps.accounts.models import User
from apps.claims.models import Claim, ClaimDocument, ClaimDocumentPage
from apps.rag.embeddings import reset_embedding_provider
from apps.rag.retrieval import reset_reranker
from apps.rag.vectorstore import reset_vector_store
from apps.tenants.models import Tenant, TenantMembership

PASSWORD = "TestPassword123!"

RAG_TEST_SETTINGS = {
    "RAG_AUTO_INGEST": True,
    "RAG_VECTOR_STORE": "qdrant",
    "RAG_QDRANT_URL": "",
    "RAG_QDRANT_LOCATION": ":memory:",
    "RAG_QDRANT_API_KEY": "",
    "RAG_EMBEDDING_PROVIDER": "hashing",
    "RAG_HASHING_DIMENSION": 64,
    "RAG_EMBEDDING_DIMENSION": 0,
    "RAG_EMBEDDING_BATCH_SIZE": 4,
    "RAG_CHUNK_SIZE": 120,
    "RAG_CHUNK_OVERLAP": 20,
    "RAG_INGESTION_MAX_RETRIES": 2,
    "RAG_INGESTION_RETRY_BACKOFF": 0,
    "RAG_INGESTION_STALE_SECONDS": 900,
    # Phase 8 retrieval defaults (individual tests override where needed).
    "RAG_RETRIEVAL_STRATEGY": "hybrid",
    "RAG_RETRIEVAL_TOP_K": 10,
    "RAG_RETRIEVAL_CANDIDATE_K": 20,
    "RAG_BM25_MAX_CHUNKS": 1000,
    "RAG_CONTEXT_MAX_TOKENS": 800,
    "RAG_CONTEXT_MAX_CHARS": 3000,
    "RAG_QUERY_MAX_LENGTH": 500,
    "RAG_RERANK_PROVIDER": "none",
}


class RagTestBase(TestCase):
    client_class = APIClient

    @classmethod
    def setUpClass(cls):
        cls._media_root = tempfile.mkdtemp(prefix="rag-ingestion-test-")
        cls._settings_override = override_settings(
            MEDIA_ROOT=cls._media_root, **RAG_TEST_SETTINGS
        )
        cls._settings_override.enable()
        super().setUpClass()

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        cls._settings_override.disable()
        shutil.rmtree(cls._media_root, ignore_errors=True)

    def setUp(self):
        reset_embedding_provider()
        reset_vector_store()

    def tearDown(self):
        reset_vector_store()
        reset_reranker()

    @classmethod
    def setUpTestData(cls):
        cls.tenant = Tenant.objects.create(name="RAG Tenant", slug="rag-tenant")
        cls.other_tenant = Tenant.objects.create(
            name="Other RAG Tenant", slug="other-rag-tenant"
        )

        cls.customer = cls._make_user("rag-customer")
        cls.other_customer = cls._make_user("rag-other-customer")
        cls.admin = cls._make_user("rag-admin")
        cls.underwriter = cls._make_user("rag-underwriter")
        cls.auditor = cls._make_user("rag-auditor")
        cls.other_admin = cls._make_user("rag-other-admin")

        cls._membership(cls.customer, cls.tenant, TenantMembership.Role.CUSTOMER)
        cls._membership(cls.admin, cls.tenant, TenantMembership.Role.ADMIN)
        cls._membership(
            cls.underwriter, cls.tenant, TenantMembership.Role.UNDERWRITER
        )
        cls._membership(cls.auditor, cls.tenant, TenantMembership.Role.AUDITOR)
        cls._membership(
            cls.other_customer, cls.other_tenant, TenantMembership.Role.CUSTOMER
        )
        cls._membership(
            cls.other_admin, cls.other_tenant, TenantMembership.Role.ADMIN
        )

        cls.claim = Claim.objects.create(
            tenant=cls.tenant,
            customer=cls.customer,
            claim_number="CLM-RAG-1",
            claim_amount="1000.00",
        )
        cls.second_claim = Claim.objects.create(
            tenant=cls.tenant,
            customer=cls.customer,
            claim_number="CLM-RAG-2",
            claim_amount="2000.00",
        )
        cls.other_claim = Claim.objects.create(
            tenant=cls.other_tenant,
            customer=cls.other_customer,
            claim_number="CLM-RAG-OTHER",
            claim_amount="3000.00",
        )

    @classmethod
    def _make_user(cls, username):
        return User.objects.create_user(
            email=f"{username}@example.com",
            username=username,
            password=PASSWORD,
        )

    @classmethod
    def _membership(cls, user, tenant, role):
        return TenantMembership.objects.create(user=user, tenant=tenant, role=role)

    def create_document(
        self,
        *,
        claim=None,
        pages=("Claim form page one with policy details.",),
        mime_type="application/pdf",
        status=None,
        original_name="claim.pdf",
    ):
        """
        Create a claim document and its Phase 6 page rows.

        ``pages`` is a sequence of ``(page_number, text)`` tuples or a sequence
        of bare text strings (numbered from 1).
        """
        claim = claim or self.claim
        document = ClaimDocument.objects.create(
            claim=claim,
            uploaded_by=self.customer,
            original_name=original_name,
            mime_type=mime_type,
            size=100,
            status=status or ClaimDocument.Status.COMPLETED,
            file=f"claims/test/{uuid.uuid4().hex}.pdf",
        )

        rows = []
        for index, page in enumerate(pages, start=1):
            if isinstance(page, tuple):
                page_number, text = page
            else:
                page_number, text = index, page
            rows.append(
                ClaimDocumentPage(
                    document=document,
                    page_number=page_number,
                    text=text,
                    char_count=len(text),
                )
            )
        ClaimDocumentPage.objects.bulk_create(rows)
        return document

    def authenticate(self, user, tenant):
        response = self.client.post(
            "/api/auth/login/",
            {"email": user.email, "password": PASSWORD},
            format="json",
        )
        assert response.status_code == 200, response.data
        self.client.credentials(
            HTTP_AUTHORIZATION=f"Bearer {response.data['access']}",
            HTTP_X_TENANT_ID=str(tenant.id),
        )

    def ingestion_url(self, claim, document):
        return f"/api/claims/{claim.id}/documents/{document.id}/ingestion/"

    def reindex_url(self, claim, document):
        return (
            f"/api/claims/{claim.id}/documents/{document.id}/ingestion/reindex/"
        )
