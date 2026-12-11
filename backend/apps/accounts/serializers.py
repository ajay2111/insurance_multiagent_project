from rest_framework import serializers

from rest_framework_simplejwt.serializers import TokenObtainPairSerializer


class EmailTokenObtainPairSerializer(TokenObtainPairSerializer):
    """Login serializer that treats the email address case-insensitively."""

    def validate(self, attrs):
        attrs[self.username_field] = attrs[self.username_field].strip().lower()
        return super().validate(attrs)


class TenantContextSerializer(serializers.Serializer):
    """Read-only response for the tenant context endpoint."""

    user = serializers.EmailField(read_only=True)
    tenant_id = serializers.CharField(read_only=True)
    tenant_name = serializers.CharField(read_only=True)
    role = serializers.CharField(read_only=True)
    message = serializers.CharField(read_only=True)
