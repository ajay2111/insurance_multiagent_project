from rest_framework import serializers

from .models import DocumentIngestion


class DocumentIngestionStatusSerializer(serializers.ModelSerializer):
    """
    Public ingestion status.

    Deliberately excludes chunk text, vector payloads, filesystem paths,
    collection names and stack traces.
    """

    document_id = serializers.IntegerField(read_only=True)
    error = serializers.SerializerMethodField()

    class Meta:
        model = DocumentIngestion
        fields = [
            "document_id",
            "status",
            "chunk_count",
            "page_count",
            "embedding_model",
            "embedding_model_version",
            "embedding_dimension",
            "retry_count",
            "started_at",
            "completed_at",
            "updated_at",
            "error",
        ]
        read_only_fields = fields

    def get_error(self, obj) -> str | None:
        return obj.error_message or None
