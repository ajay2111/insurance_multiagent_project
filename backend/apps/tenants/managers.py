from django.db import models


class TenantQuerySet(models.QuerySet):
    """QuerySet that can be scoped to a single tenant."""

    tenant_field = "tenant"

    def for_tenant(self, tenant):
        if tenant is None:
            raise ValueError("Tenant context is required")
        return self.filter(**{self.tenant_field: tenant})


class TenantManager(models.Manager.from_queryset(TenantQuerySet)):
    """Manager exposing ``for_tenant()`` on top of :class:`TenantQuerySet`."""
