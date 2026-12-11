from rest_framework.permissions import BasePermission

from apps.tenants.models import TenantMembership

READ_ROLES = {
    TenantMembership.Role.ADMIN,
    TenantMembership.Role.UNDERWRITER,
    TenantMembership.Role.AGENT,
    TenantMembership.Role.CUSTOMER,
    TenantMembership.Role.AUDITOR,
}

CREATE_ROLES = {
    TenantMembership.Role.ADMIN,
    TenantMembership.Role.UNDERWRITER,
    TenantMembership.Role.AGENT,
    TenantMembership.Role.CUSTOMER,
}

STATUS_ROLES = {
    TenantMembership.Role.ADMIN,
    TenantMembership.Role.UNDERWRITER,
}

DOCUMENT_UPLOAD_ROLES = {
    TenantMembership.Role.ADMIN,
    TenantMembership.Role.UNDERWRITER,
    TenantMembership.Role.AGENT,
    TenantMembership.Role.CUSTOMER,
}

# Re-indexing rebuilds vectors from private document content, so it is limited
# to staff roles. Deleting an index is destructive and admin-only.
INGESTION_REINDEX_ROLES = {
    TenantMembership.Role.ADMIN,
    TenantMembership.Role.UNDERWRITER,
}

INGESTION_DELETE_ROLES = {
    TenantMembership.Role.ADMIN,
}


class ClaimPermission(BasePermission):
    """
    Role-based access for the claim endpoints.

    The authenticated tenant membership is required (``TenantRequiredPermission``
    runs first); this class only decides which roles may perform which action.
    Unknown actions fail closed.
    """

    message = "Your tenant role does not allow this action."

    def has_permission(self, request, view):
        membership = getattr(request, "membership", None)
        if membership is None:
            return False

        action = getattr(view, "action", None)

        if action in {
            "list",
            "retrieve",
            "document_status",
            "retrieval_search",
        }:
            allowed_roles = READ_ROLES
        elif action == "document_ingestion":
            allowed_roles = (
                INGESTION_DELETE_ROLES
                if request.method == "DELETE"
                else READ_ROLES
            )
        elif action == "create":
            allowed_roles = CREATE_ROLES
        elif action == "status":
            allowed_roles = STATUS_ROLES
        elif action == "documents":
            allowed_roles = (
                DOCUMENT_UPLOAD_ROLES if request.method == "POST" else READ_ROLES
            )
        elif action == "document_ingestion_reindex":
            allowed_roles = INGESTION_REINDEX_ROLES
        else:
            return False

        return membership.role in allowed_roles
