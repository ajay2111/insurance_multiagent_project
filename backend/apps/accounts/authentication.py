from uuid import UUID

from rest_framework.exceptions import PermissionDenied, ValidationError
from rest_framework_simplejwt.authentication import JWTAuthentication

from apps.tenants.models import TenantMembership


class TenantJWTAuthentication(JWTAuthentication):
    """
    JWT authentication that resolves the active tenant from ``X-Tenant-ID``.

    On success the request gets two extra attributes:

    * ``request.tenant``     -> the :class:`apps.tenants.models.Tenant`
    * ``request.membership`` -> the user's :class:`TenantMembership` in that tenant

    The header is optional. When it is absent, the request stays authenticated
    but has no tenant context; tenant-scoped views reject it with 403.
    """

    tenant_header = "X-Tenant-ID"

    def authenticate(self, request):
        result = super().authenticate(request)

        if result is None:
            return None

        user, token = result
        self._attach_tenant_context(request, user)
        return user, token

    def _attach_tenant_context(self, request, user):
        raw_tenant_id = request.headers.get(self.tenant_header)

        if not raw_tenant_id:
            return

        try:
            tenant_id = UUID(raw_tenant_id.strip())
        except (ValueError, TypeError, AttributeError):
            raise ValidationError(
                {"detail": "Invalid tenant ID", "code": "invalid_tenant_id"}
            )

        membership = (
            TenantMembership.objects.select_related("tenant")
            .filter(
                user=user,
                tenant_id=tenant_id,
                is_active=True,
                tenant__is_active=True,
            )
            .first()
        )

        # Same response for "tenant does not exist" and "not a member" so we
        # do not leak which tenant IDs are valid.
        if membership is None:
            raise PermissionDenied("You do not have access to this tenant.")

        request.tenant = membership.tenant
        request.membership = membership
