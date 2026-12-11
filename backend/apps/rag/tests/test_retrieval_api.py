"""API tests for the Phase 8 retrieval endpoint."""

from unittest.mock import patch

from rest_framework import status

from apps.rag import services
from apps.rag.errors import RetrievalUnavailableError
from apps.rag.tests.base import PASSWORD, RagTestBase

TEXT = (
    "Vehicle collision policy deductible coverage for the insured car. "
    "Repair and body work are covered. "
) * 4


class RetrievalAPITests(RagTestBase):
    def setUp(self):
        super().setUp()
        self.document = self.create_document(
            pages=[(1, TEXT)], original_name="policy.pdf"
        )
        services.ingest_document(self.document.id)

    def url(self, claim):
        return f"/api/claims/{claim.id}/retrieval/search/"

    def test_customer_can_search_own_claim(self):
        self.authenticate(self.customer, self.tenant)

        response = self.client.post(
            self.url(self.claim),
            {"query": "vehicle deductible"},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK, response.data)
        self.assertFalse(response.data["no_answer"])
        self.assertTrue(response.data["matches"])
        self.assertTrue(response.data["citations"])
        self.assertTrue(response.data["context"])
        self.assertNotIn("tenant_id", response.data)
        match = response.data["matches"][0]
        self.assertEqual(match["claim_id"], self.claim.id)
        self.assertEqual(match["document_id"], self.document.id)
        citation = response.data["citations"][0]
        self.assertEqual(citation["citation_id"], "S1")
        self.assertEqual(citation["page_number"], 1)
        self.assertEqual(citation["document_name"], "policy.pdf")
        self.assertEqual(citation["chunk_id"], match["chunk_id"])

    def test_requires_authentication(self):
        response = self.client.post(
            self.url(self.claim), {"query": "vehicle"}, format="json"
        )
        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_tenant_isolation_returns_404(self):
        self.authenticate(self.customer, self.tenant)
        other = self.create_document(claim=self.other_claim)
        response = self.client.post(
            self.url(self.other_claim), {"query": "vehicle"}, format="json"
        )
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertNotEqual(other.claim_id, self.claim.id)

    def test_customer_cannot_search_another_customers_claim(self):
        from apps.accounts.models import User
        from apps.claims.models import Claim
        from apps.tenants.models import TenantMembership

        other_user = User.objects.create_user(
            email="other-customer@example.com",
            username="other-customer",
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
            claim_number="CLM-SEARCH-OTHER",
            claim_amount="100.00",
        )
        self.authenticate(self.customer, self.tenant)

        response = self.client.post(
            self.url(other_claim), {"query": "vehicle"}, format="json"
        )
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_blank_query_is_rejected(self):
        self.authenticate(self.customer, self.tenant)
        response = self.client.post(
            self.url(self.claim), {"query": "   "}, format="json"
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_unknown_strategy_is_rejected(self):
        self.authenticate(self.customer, self.tenant)
        response = self.client.post(
            self.url(self.claim),
            {"query": "vehicle", "strategy": "magic"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_invalid_top_k_is_rejected(self):
        self.authenticate(self.customer, self.tenant)
        response = self.client.post(
            self.url(self.claim),
            {"query": "vehicle", "top_k": 0},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_strategy_override_is_honoured(self):
        self.authenticate(self.customer, self.tenant)
        response = self.client.post(
            self.url(self.claim),
            {"query": "vehicle deductible", "strategy": "sparse"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["strategy"], "sparse")

    def test_sparse_strategy_no_answer(self):
        self.authenticate(self.customer, self.tenant)
        response = self.client.post(
            self.url(self.claim),
            {"query": "xylophone quasar", "strategy": "sparse"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data["no_answer"])
        self.assertEqual(response.data["no_answer_reason"], "no_results")

    def test_auditor_can_search(self):
        self.authenticate(self.auditor, self.tenant)
        response = self.client.post(
            self.url(self.claim), {"query": "vehicle"}, format="json"
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_backend_failure_returns_503(self):
        self.authenticate(self.customer, self.tenant)
        with patch(
            "apps.rag.retrieval.engine.RetrievalEngine.search",
            side_effect=RetrievalUnavailableError("down"),
        ):
            response = self.client.post(
                self.url(self.claim), {"query": "vehicle"}, format="json"
            )
        self.assertEqual(response.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_retrieval_does_not_leak_other_tenant_vectors(self):
        # Ingest an identical document for the other tenant; the response must
        # still reference only the requesting tenant's claim/document.
        other_document = self.create_document(
            claim=self.other_claim,
            pages=[(1, TEXT)],
            original_name="other.pdf",
        )
        services.ingest_document(other_document.id)

        self.authenticate(self.customer, self.tenant)
        response = self.client.post(
            self.url(self.claim),
            {"query": "vehicle deductible", "top_k": 20},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        document_ids = {match["document_id"] for match in response.data["matches"]}
        self.assertIn(self.document.id, document_ids)
        self.assertNotIn(other_document.id, document_ids)
