import os
import shutil
import tempfile
from decimal import Decimal

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from rest_framework import status
from rest_framework.test import APITestCase

from apps.accounts.models import User
from apps.tenants.models import Tenant, TenantMembership

from .models import Claim, ClaimDocument

PASSWORD = "TestPassword123!"
TEST_MEDIA_ROOT = tempfile.mkdtemp(prefix="claims-test-media-")

PDF_BYTES = b"%PDF-1.4\n% test claim document\n"
PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


def upload(name="scan.pdf", content=PDF_BYTES):
    return SimpleUploadedFile(name, content, content_type="application/pdf")


@override_settings(MEDIA_ROOT=TEST_MEDIA_ROOT, CLAIM_DOCUMENT_MAX_SIZE=1024 * 1024)
class ClaimAPITests(APITestCase):
    @classmethod
    def setUpTestData(cls):
        cls.admin = User.objects.create_user(
            email="admin@example.com", password=PASSWORD, username="admin"
        )
        cls.underwriter = User.objects.create_user(
            email="underwriter@example.com", password=PASSWORD, username="underwriter"
        )
        cls.agent = User.objects.create_user(
            email="agent@example.com", password=PASSWORD, username="agent"
        )
        cls.customer = User.objects.create_user(
            email="customer@example.com", password=PASSWORD, username="customer"
        )
        cls.second_customer = User.objects.create_user(
            email="customer2@example.com", password=PASSWORD, username="customer2"
        )
        cls.auditor = User.objects.create_user(
            email="auditor@example.com", password=PASSWORD, username="auditor"
        )
        cls.other_admin = User.objects.create_user(
            email="other-admin@example.com", password=PASSWORD, username="other-admin"
        )

        cls.tenant_a = Tenant.objects.create(name="Insurance Company A", slug="insurance-a")
        cls.tenant_b = Tenant.objects.create(name="Insurance Company B", slug="insurance-b")

        for user, role in (
            (cls.admin, TenantMembership.Role.ADMIN),
            (cls.underwriter, TenantMembership.Role.UNDERWRITER),
            (cls.agent, TenantMembership.Role.AGENT),
            (cls.customer, TenantMembership.Role.CUSTOMER),
            (cls.second_customer, TenantMembership.Role.CUSTOMER),
            (cls.auditor, TenantMembership.Role.AUDITOR),
        ):
            TenantMembership.objects.create(user=user, tenant=cls.tenant_a, role=role)

        TenantMembership.objects.create(
            user=cls.other_admin, tenant=cls.tenant_b, role=TenantMembership.Role.ADMIN
        )

        # Seed claims created directly (bypassing the API) to test listing.
        cls.claim_admin = Claim.objects.create(
            tenant=cls.tenant_a,
            customer=cls.admin,
            claim_number="CLM-SEED-1",
            claim_amount="1000.00",
            created_by=cls.admin,
            updated_by=cls.admin,
        )
        cls.claim_customer = Claim.objects.create(
            tenant=cls.tenant_a,
            customer=cls.customer,
            claim_number="CLM-SEED-2",
            claim_amount="2000.00",
            created_by=cls.customer,
            updated_by=cls.customer,
        )
        cls.claim_other_tenant = Claim.objects.create(
            tenant=cls.tenant_b,
            customer=cls.other_admin,
            claim_number="CLM-SEED-B1",
            claim_amount="3000.00",
            created_by=cls.other_admin,
            updated_by=cls.other_admin,
        )

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(TEST_MEDIA_ROOT, ignore_errors=True)

    # --- helpers ----------------------------------------------------------

    def authenticate(self, user, tenant=None):
        response = self.client.post(
            "/api/auth/login/",
            {"email": user.email, "password": PASSWORD},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)

        credentials = {"HTTP_AUTHORIZATION": f"Bearer {response.data['access']}"}
        if tenant is not None:
            credentials["HTTP_X_TENANT_ID"] = str(tenant.id)
        self.client.credentials(**credentials)

    def create_claim(self, payload):
        return self.client.post("/api/claims/", payload, format="json")

    def status_url(self, claim):
        return f"/api/claims/{claim.id}/status/"

    def documents_url(self, claim):
        return f"/api/claims/{claim.id}/documents/"

    # --- creation ---------------------------------------------------------

    def test_create_claim_generates_number_and_audit_fields(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.create_claim({"claim_amount": "50000.00"})

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["claim_number"], "CLM-000001")
        self.assertEqual(response.data["status"], Claim.Status.SUBMITTED)
        self.assertEqual(response.data["created_by"], "customer@example.com")
        self.assertEqual(response.data["updated_by"], "customer@example.com")

        claim = Claim.objects.get(claim_number="CLM-000001")
        self.assertEqual(claim.tenant, self.tenant_a)
        self.assertEqual(claim.customer, self.customer)
        self.assertEqual(claim.created_by, self.customer)

    def test_claim_numbers_are_sequential_per_tenant(self):
        self.authenticate(self.admin, self.tenant_a)
        first = self.create_claim({"claim_amount": "10.00"})
        second = self.create_claim({"claim_amount": "20.00"})

        self.authenticate(self.other_admin, self.tenant_b)
        other_tenant = self.create_claim({"claim_amount": "30.00"})

        self.assertEqual(first.data["claim_number"], "CLM-000001")
        self.assertEqual(second.data["claim_number"], "CLM-000002")
        self.assertEqual(other_tenant.data["claim_number"], "CLM-000001")

    def test_client_cannot_spoof_tenant_customer_or_status(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.create_claim(
            {
                "claim_amount": "100.00",
                "tenant": str(self.tenant_b.id),
                "customer": self.second_customer.id,
                "status": Claim.Status.PAID,
            }
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        claim = Claim.objects.get(claim_number="CLM-000001")
        self.assertEqual(claim.tenant, self.tenant_a)
        self.assertEqual(claim.customer, self.customer)
        self.assertEqual(claim.status, Claim.Status.SUBMITTED)

    def test_invalid_claim_amounts_are_rejected(self):
        self.authenticate(self.customer, self.tenant_a)

        for amount in ("0.00", "-5.00", "abc"):
            with self.subTest(amount=amount):
                response = self.create_claim({"claim_amount": amount})
                self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
                self.assertIn("claim_amount", response.data)

    def test_missing_claim_amount_is_rejected(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.create_claim({})

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("claim_amount", response.data)

    def test_idempotency_key_prevents_duplicate_submission(self):
        self.authenticate(self.customer, self.tenant_a)
        payload = {"claim_amount": "100.00", "idempotency_key": "idem-123"}

        first = self.create_claim(payload)
        second = self.create_claim(payload)

        self.assertEqual(first.status_code, status.HTTP_201_CREATED)
        self.assertEqual(second.status_code, status.HTTP_200_OK)
        self.assertEqual(first.data["id"], second.data["id"])
        self.assertEqual(
            Claim.objects.filter(idempotency_key="idem-123").count(), 1
        )

    # --- roles & listing --------------------------------------------------

    def test_customer_sees_only_own_claims(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.client.get("/api/claims/")

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            [item["claim_number"] for item in response.data], ["CLM-SEED-2"]
        )

    def test_admin_and_underwriter_see_all_tenant_claims(self):
        for user in (self.admin, self.underwriter):
            with self.subTest(user=user.email):
                self.authenticate(user, self.tenant_a)
                response = self.client.get("/api/claims/")
                self.assertEqual(response.status_code, status.HTTP_200_OK)
                numbers = {item["claim_number"] for item in response.data}
                self.assertEqual(numbers, {"CLM-SEED-1", "CLM-SEED-2"})

    def test_auditor_can_read_but_not_create(self):
        self.authenticate(self.auditor, self.tenant_a)

        self.assertEqual(
            self.client.get("/api/claims/").status_code, status.HTTP_200_OK
        )
        self.assertEqual(
            self.create_claim({"claim_amount": "10.00"}).status_code,
            status.HTTP_403_FORBIDDEN,
        )

    def test_agent_can_create_claim(self):
        self.authenticate(self.agent, self.tenant_a)

        response = self.create_claim({"claim_amount": "10.00"})

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)

    def test_customer_cannot_retrieve_other_customers_claim(self):
        self.authenticate(self.customer, self.tenant_a)

        own = self.client.get(f"/api/claims/{self.claim_customer.id}/")
        other = self.client.get(f"/api/claims/{self.claim_admin.id}/")

        self.assertEqual(own.status_code, status.HTTP_200_OK)
        self.assertEqual(other.status_code, status.HTTP_404_NOT_FOUND)

    def test_cannot_retrieve_other_tenants_claim(self):
        self.authenticate(self.admin, self.tenant_a)

        response = self.client.get(f"/api/claims/{self.claim_other_tenant.id}/")

        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    # --- tenant context ---------------------------------------------------

    def test_unauthenticated_request_is_rejected(self):
        response = self.client.get("/api/claims/")

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_missing_tenant_header_is_forbidden(self):
        self.authenticate(self.admin)

        response = self.client.get("/api/claims/")

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_unauthorized_tenant_is_forbidden(self):
        # Admin of tenant A trying to use tenant B's ID.
        self.authenticate(self.admin, self.tenant_b)

        response = self.client.get("/api/claims/")

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    # --- status transitions ----------------------------------------------

    def test_valid_status_transitions(self):
        self.authenticate(self.underwriter, self.tenant_a)

        for new_status in (
            Claim.Status.UNDER_REVIEW,
            Claim.Status.APPROVED,
            Claim.Status.PAID,
        ):
            with self.subTest(new_status=new_status):
                response = self.client.patch(
                    self.status_url(self.claim_admin),
                    {"status": new_status},
                    format="json",
                )
                self.assertEqual(response.status_code, status.HTTP_200_OK)
                self.assertEqual(response.data["status"], new_status)

        self.claim_admin.refresh_from_db()
        self.assertEqual(self.claim_admin.status, Claim.Status.PAID)

    def test_invalid_status_transition_is_rejected(self):
        self.authenticate(self.underwriter, self.tenant_a)

        response = self.client.patch(
            self.status_url(self.claim_admin),
            {"status": Claim.Status.APPROVED},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("status", response.data)

    def test_same_status_is_rejected(self):
        self.authenticate(self.underwriter, self.tenant_a)

        response = self.client.patch(
            self.status_url(self.claim_admin),
            {"status": Claim.Status.SUBMITTED},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_invalid_status_value_is_rejected(self):
        self.authenticate(self.underwriter, self.tenant_a)

        response = self.client.patch(
            self.status_url(self.claim_admin),
            {"status": "LOST"},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_customer_cannot_change_status(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.client.patch(
            self.status_url(self.claim_customer),
            {"status": Claim.Status.UNDER_REVIEW},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_auditor_cannot_change_status(self):
        self.authenticate(self.auditor, self.tenant_a)

        response = self.client.patch(
            self.status_url(self.claim_admin),
            {"status": Claim.Status.UNDER_REVIEW},
            format="json",
        )

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_status_change_records_updated_by(self):
        self.authenticate(self.underwriter, self.tenant_a)

        self.client.patch(
            self.status_url(self.claim_admin),
            {"status": Claim.Status.UNDER_REVIEW},
            format="json",
        )

        self.claim_admin.refresh_from_db()
        self.assertEqual(self.claim_admin.updated_by, self.underwriter)

    # --- documents --------------------------------------------------------

    def test_upload_document_stores_server_derived_metadata(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload()},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["original_name"], "scan.pdf")
        self.assertEqual(response.data["mime_type"], "application/pdf")
        self.assertEqual(response.data["size"], len(PDF_BYTES))
        self.assertEqual(response.data["status"], ClaimDocument.Status.PENDING)
        self.assertEqual(response.data["uploaded_by"], "customer@example.com")

        document = ClaimDocument.objects.get(id=response.data["id"])
        self.assertEqual(document.tenant, self.tenant_a)
        self.assertEqual(document.claim, self.claim_customer)
        self.assertNotIn("scan", document.file.name)
        self.assertTrue(document.file.name.startswith(f"claims/{self.tenant_a.id}/"))
        self.assertTrue(os.path.exists(document.file.path))

    def test_upload_rejects_disallowed_extension(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload(name="malware.exe")},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("file", response.data)

    def test_upload_rejects_content_extension_mismatch(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload(name="fake.pdf", content=PNG_BYTES)},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("file", response.data)

    def test_upload_rejects_unrecognised_content(self):
        self.authenticate(self.customer, self.tenant_a)

        response = self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload(content=b"not a real document")},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("file", response.data)

    def test_upload_rejects_oversized_file(self):
        self.authenticate(self.customer, self.tenant_a)
        oversized = b"%PDF-1.4\n" + b"0" * (1024 * 1024 + 1)

        response = self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload(content=oversized)},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("file", response.data)

    def test_auditor_cannot_upload_documents(self):
        self.authenticate(self.auditor, self.tenant_a)

        response = self.client.post(
            self.documents_url(self.claim_admin),
            {"file": upload()},
            format="multipart",
        )

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_document_list_is_scoped_to_claim_and_tenant(self):
        self.authenticate(self.customer, self.tenant_a)
        self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload()},
            format="multipart",
        )

        own = self.client.get(self.documents_url(self.claim_customer))
        other_customers_claim = self.client.get(self.documents_url(self.claim_admin))
        other_tenant = self.client.get(f"/api/claims/{self.claim_other_tenant.id}/documents/")

        self.assertEqual(own.status_code, status.HTTP_200_OK)
        self.assertEqual(len(own.data), 1)
        self.assertEqual(other_customers_claim.status_code, status.HTTP_404_NOT_FOUND)
        self.assertEqual(other_tenant.status_code, status.HTTP_404_NOT_FOUND)

    def test_underwriter_can_list_documents_of_any_tenant_claim(self):
        self.authenticate(self.customer, self.tenant_a)
        self.client.post(
            self.documents_url(self.claim_customer),
            {"file": upload()},
            format="multipart",
        )

        self.authenticate(self.underwriter, self.tenant_a)
        response = self.client.get(self.documents_url(self.claim_admin))

        self.assertEqual(response.status_code, status.HTTP_200_OK)

    # --- API documentation ------------------------------------------------

    def test_openapi_schema_is_available(self):
        response = self.client.get("/api/schema/")

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn(b"Insurance Agent Platform API", response.content)

    def test_swagger_ui_is_available(self):
        response = self.client.get("/api/docs/")

        self.assertEqual(response.status_code, status.HTTP_200_OK)


class ClaimModelTests(APITestCase):
    def test_document_tenant_is_derived_from_claim(self):
        tenant = Tenant.objects.create(name="Insurance Company A", slug="insurance-a")
        user = User.objects.create_user(
            email="model@example.com", password=PASSWORD, username="model"
        )
        claim = Claim.objects.create(
            tenant=tenant,
            customer=user,
            claim_number="CLM-1",
            claim_amount=Decimal("10.00"),
        )

        document = ClaimDocument(claim=claim, file="claim_documents/test.pdf")

        self.assertEqual(document.tenant, tenant)
        self.assertEqual(claim.tenant, tenant)
