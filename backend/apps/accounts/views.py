from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.views import TokenObtainPairView

from apps.tenants.permissions import TenantRequiredPermission

from .serializers import EmailTokenObtainPairSerializer, TenantContextSerializer


class LoginView(TokenObtainPairView):
    """POST email + password, receive ``access`` and ``refresh`` JWTs."""

    serializer_class = EmailTokenObtainPairSerializer


@extend_schema(
    parameters=[
        OpenApiParameter(
            name="X-Tenant-ID",
            type=str,
            location=OpenApiParameter.HEADER,
            required=True,
            description="UUID of the tenant the request is scoped to.",
        )
    ],
    responses={200: TenantContextSerializer},
)
class TenantContextView(APIView):
    """Echo back the tenant context resolved from the ``X-Tenant-ID`` header."""

    permission_classes = [IsAuthenticated, TenantRequiredPermission]

    def get(self, request):
        return Response(
            {
                "user": request.user.email,
                "tenant_id": str(request.tenant.id),
                "tenant_name": request.tenant.name,
                "role": request.membership.role,
                "message": "Tenant context verified",
            }
        )
