from decimal import Decimal

from rest_framework import serializers

from .models import Claim, ClaimDocument


class ClaimSerializer(serializers.ModelSerializer):
    claim_amount = serializers.DecimalField(
        max_digits=12,
        decimal_places=2,
        min_value=Decimal("0.01"),
    )
    created_by = serializers.EmailField(
        source="created_by.email", read_only=True, allow_null=True
    )
    updated_by = serializers.EmailField(
        source="updated_by.email", read_only=True, allow_null=True
    )
    idempotency_key = serializers.CharField(
        max_length=64,
        required=False,
        write_only=True,
        allow_null=True,
        allow_blank=False,
    )

    class Meta:
        model = Claim
        fields = [
            "id",
            "claim_number",
            "claim_amount",
            "status",
            "created_by",
            "updated_by",
            "created_at",
            "updated_at",
            "idempotency_key",
        ]
        read_only_fields = [
            "id",
            "claim_number",
            "status",
            "created_by",
            "updated_by",
            "created_at",
            "updated_at",
        ]


class ClaimStatusSerializer(serializers.Serializer):
    status = serializers.ChoiceField(choices=Claim.Status.choices)


class ClaimDocumentSerializer(serializers.ModelSerializer):
    uploaded_by = serializers.EmailField(
        source="uploaded_by.email", read_only=True, allow_null=True
    )

    class Meta:
        model = ClaimDocument
        fields = [
            "id",
            "original_name",
            "mime_type",
            "size",
            "status",
            "uploaded_by",
            "created_at",
        ]
        read_only_fields = fields


class ClaimDocumentUploadSerializer(serializers.Serializer):
    file = serializers.FileField(write_only=True)


class ClaimDocumentStatusSerializer(serializers.ModelSerializer):
    uploaded_at = serializers.DateTimeField(source="created_at", read_only=True)
    error = serializers.SerializerMethodField()

    class Meta:
        model = ClaimDocument
        fields = [
            "id",
            "status",
            "retry_count",
            "uploaded_at",
            "processing_completed_at",
            "page_count",
            "error",
        ]
        read_only_fields = fields

    def get_error(self, obj) -> str | None:
        # ``error_message`` is always written server-side and sanitized.
        return obj.error_message or None
