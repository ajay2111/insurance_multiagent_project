    from rest_framework.permissions import BasePermission


class TenantRequiredPermission(BasePermission):
    """Require a resolved, active tenant membership on the request."""

    message = "Tenant context is required. Provide a valid X-Tenant-ID header."

    def has_permission(self, request, view):
        return bool(
            getattr(request, "tenant", None) is not None
            and getattr(request, "membership", None) is not None
        )


class HasTenantRole(BasePermission):
    """Allow access only when the membership role is in ``allowed_roles``."""

    allowed_roles = ()
    message = "Your tenant role does not allow this action."

    def has_permission(self, request, view):
        membership = getattr(request, "membership", None)
        if membership is None:
            return False
        if not self.allowed_roles:
            return True
        return membership.role in self.allowed_roles


def has_tenant_role(*roles):
    """
    Build a permission class restricted to the given membership roles.

    Usage::

        permission_classes = [IsAuthenticated, has_tenant_role("ADMIN", "UNDERWRITER")]
    """
    return type(
        "HasTenantRolePermission",
        (HasTenantRole,),
        {"allowed_roles": tuple(roles)},
    )
