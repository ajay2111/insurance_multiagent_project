from types import SimpleNamespace

from django.contrib.auth import authenticate, get_user_model
from django.db import IntegrityError, transaction
from django.test import TestCase
from rest_framework import status
from rest_framework.test import APITestCase

from apps.tenants.models import Tenant, TenantMembership
from apps.tenants.permissions import has_tenant_role

User = get_user_model()

PASSWORD = "TestPassword123!"


class UserModelTests(TestCase):
    def test_create_user_with_email(self):
        user = User.objects.create_user(
            email="Ajay@Example.COM",
            password="s3cret-pass",
            username="ajay",
        )

        self.assertEqual(user.email, "ajay@example.com")
        self.assertTrue(user.check_password("s3cret-pass"))
        self.assertTrue(user.is_active)
        self.assertFalse(user.is_staff)
        self.assertIsNotNone(user.pk)

    def test_email_is_unique_case_insensitively(self):
        User.objects.create_user(email="ajay@example.com", password="x", username="a1")

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                User.objects.create_user(
                    email="AJAY@example.com", password="x", username="a2"
                )

    def test_authentication_uses_email(self):
        User.objects.create_user(
            email="ajay@example.com", password="pw12345", username="ajay"
        )

        user = authenticate(username="ajay@example.com", password="pw12345")
        self.assertIsNotNone(user)
        self.assertEqual(user.email, "ajay@example.com")

    def test_create_superuser(self):
        admin = User.objects.create_superuser(
            email="admin@example.com", password="pw12345", username="admin"
        )

        self.assertTrue(admin.is_staff)
        self.assertTrue(admin.is_superuser)
        self.assertTrue(admin.is_active)

    def test_str_returns_email(self):
        user = User(email="ajay@example.com")
        self.assertEqual(str(user), "ajay@example.com")


class TenantAuthAPITests(APITestCase):
    """Phase 4.1: JWT login, tenant isolation and role permissions."""

    @classmethod
    def setUpTestData(cls):
        cls.ajay = User.objects.create_user(
            email="ajay@example.com", password=PASSWORD, username="ajay"
        )
        cls.rahul = User.objects.create_user(
            email="rahul@example.com", password=PASSWORD, username="rahul"
        )
        cls.tenant_a = Tenant.objects.create(name="Insurance Company A", slug="insurance-a")
        cls.tenant_b = Tenant.objects.create(name="Insurance Company B", slug="insurance-b")

        # Ajay is ADMIN of Tenant A only.
        cls.ajay_membership_a = TenantMembership.objects.create(
            user=cls.ajay,
            tenant=cls.tenant_a,
            role=TenantMembership.Role.ADMIN,
        )
        # Rahul is CUSTOMER of Tenant A.
        cls.rahul_membership_a = TenantMembership.objects.create(
            user=cls.rahul,
            tenant=cls.tenant_a,
            role=TenantMembership.Role.CUSTOMER,
        )

    def login(self, email="ajay@example.com", password=PASSWORD):
        return self.client.post(
            "/api/auth/login/",
            {"email": email, "password": password},
            format="json",
        )

    def authenticate(self, user=None, tenant=None):
        response = self.login(user or "ajay@example.com")
        access = response.data["access"]
        credentials = {"HTTP_AUTHORIZATION": f"Bearer {access}"}
        if tenant is not None:
            credentials["HTTP_X_TENANT_ID"] = str(tenant.id)
        self.client.credentials(**credentials)
        return access

    # --- 1. Login / JWT ---------------------------------------------------

    def test_login_returns_access_and_refresh_tokens(self):
        response = self.login()

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("access", response.data)
        self.assertIn("refresh", response.data)

    def test_login_is_case_insensitive_on_email(self):
        response = self.login(email="Ajay@Example.COM")

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("access", response.data)

    def test_login_with_wrong_password_is_rejected(self):
        response = self.login(password="wrong-password")

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    def test_access_token_can_be_refreshed(self):
        refresh = self.login().data["refresh"]

        response = self.client.post(
            "/api/auth/refresh/", {"refresh": refresh}, format="json"
        )

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("access", response.data)

    # --- 2. Tenant context ------------------------------------------------

    def test_context_with_authorized_tenant(self):
        self.authenticate(tenant=self.tenant_a)

        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["user"], "ajay@example.com")
        self.assertEqual(response.data["tenant_id"], str(self.tenant_a.id))
        self.assertEqual(response.data["tenant_name"], "Insurance Company A")
        self.assertEqual(response.data["role"], TenantMembership.Role.ADMIN)
        self.assertEqual(response.data["message"], "Tenant context verified")

    def test_context_with_unauthorized_tenant_is_forbidden(self):
        # Ajay is not a member of Tenant B.
        self.authenticate(tenant=self.tenant_b)

        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_context_without_tenant_header_is_forbidden(self):
        self.authenticate()

        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_context_with_invalid_tenant_uuid_returns_400(self):
        access = self.authenticate()
        self.client.credentials(
            HTTP_AUTHORIZATION=f"Bearer {access}",
            HTTP_X_TENANT_ID="invalid-uuid",
        )

        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertEqual(response.data["code"], "invalid_tenant_id")

    def test_context_without_token_is_unauthorized(self):
        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    # --- 3. Membership / tenant state edge cases --------------------------

    def test_inactive_membership_is_forbidden(self):
        self.ajay_membership_a.is_active = False
        self.ajay_membership_a.save(update_fields=["is_active"])
        self.authenticate(tenant=self.tenant_a)

        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_inactive_tenant_is_forbidden(self):
        self.tenant_a.is_active = False
        self.tenant_a.save(update_fields=["is_active"])
        self.authenticate(tenant=self.tenant_a)

        response = self.client.get("/api/auth/context/")

        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    # --- 4. Role-based permissions ----------------------------------------

    def test_role_permission_allows_matching_role(self):
        permission = has_tenant_role(TenantMembership.Role.ADMIN)()
        request = SimpleNamespace(membership=self.ajay_membership_a)

        self.assertTrue(permission.has_permission(request, view=None))

    def test_role_permission_rejects_other_role(self):
        permission = has_tenant_role(TenantMembership.Role.ADMIN)()
        request = SimpleNamespace(membership=self.rahul_membership_a)

        self.assertFalse(permission.has_permission(request, view=None))

    def test_role_permission_requires_membership(self):
        permission = has_tenant_role(TenantMembership.Role.ADMIN)()
        request = SimpleNamespace()

        self.assertFalse(permission.has_permission(request, view=None))
