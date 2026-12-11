import uuid

from django.conf import settings
from django.db import models


class Tenant(models.Model):
    """An insurance company (tenant) in the platform."""

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.CharField(max_length=255)
    slug = models.SlugField(max_length=255, unique=True)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ("name",)

    def __str__(self):
        return self.name


class TenantMembership(models.Model):
    """
    Link between a user and a tenant.

    A user may be a member of many tenants, but only once per tenant.
    The role is a property of the membership, not of the user.
    """

    class Role(models.TextChoices):
        ADMIN = "ADMIN", "Admin"
        UNDERWRITER = "UNDERWRITER", "Underwriter"
        AGENT = "AGENT", "Agent"
        CUSTOMER = "CUSTOMER", "Customer"
        AUDITOR = "AUDITOR", "Auditor"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="memberships",
    )
    tenant = models.ForeignKey(
        Tenant,
        on_delete=models.CASCADE,
        related_name="memberships",
    )
    role = models.CharField(max_length=20, choices=Role.choices)
    is_active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["user", "tenant"],
                name="uniq_membership_user_tenant",
            ),
        ]

    def __str__(self):
        return f"{self.user} @ {self.tenant} ({self.get_role_display()})"
