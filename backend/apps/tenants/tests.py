from django.db import IntegrityError, transaction
from django.test import TestCase

from apps.accounts.models import User

from .models import Tenant, TenantMembership


class TenantModelTests(TestCase):
    def test_slug_is_unique(self):
        Tenant.objects.create(name="Insurance A", slug="insurance-a")

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Tenant.objects.create(name="Insurance A Copy", slug="insurance-a")

    def test_str_returns_name(self):
        tenant = Tenant(name="Insurance A", slug="insurance-a")
        self.assertEqual(str(tenant), "Insurance A")


class TenantMembershipTests(TestCase):
    def setUp(self):
        self.ajay = User.objects.create_user(
            email="ajay@example.com", password="x", username="ajay"
        )
        self.rahul = User.objects.create_user(
            email="rahul@example.com", password="x", username="rahul"
        )
        self.insurance_a = Tenant.objects.create(name="Insurance A", slug="insurance-a")
        self.insurance_b = Tenant.objects.create(name="Insurance B", slug="insurance-b")

    def test_user_can_belong_to_multiple_tenants_with_different_roles(self):
        TenantMembership.objects.create(
            user=self.ajay,
            tenant=self.insurance_a,
            role=TenantMembership.Role.ADMIN,
        )
        TenantMembership.objects.create(
            user=self.ajay,
            tenant=self.insurance_b,
            role=TenantMembership.Role.UNDERWRITER,
        )
        TenantMembership.objects.create(
            user=self.rahul,
            tenant=self.insurance_a,
            role=TenantMembership.Role.CUSTOMER,
        )

        self.assertEqual(self.ajay.memberships.count(), 2)
        self.assertEqual(
            self.insurance_a.memberships.get(user=self.rahul).role,
            TenantMembership.Role.CUSTOMER,
        )

    def test_membership_is_unique_per_user_and_tenant(self):
        TenantMembership.objects.create(
            user=self.ajay,
            tenant=self.insurance_a,
            role=TenantMembership.Role.ADMIN,
        )

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                TenantMembership.objects.create(
                    user=self.ajay,
                    tenant=self.insurance_a,
                    role=TenantMembership.Role.CUSTOMER,
                )

    def test_role_display(self):
        membership = TenantMembership(
            user=self.ajay,
            tenant=self.insurance_a,
            role=TenantMembership.Role.UNDERWRITER,
        )
        self.assertEqual(membership.get_role_display(), "Underwriter")
