from django.contrib import admin

from .models import DocumentChunk, DocumentIngestion, IngestionDispatch


@admin.register(DocumentIngestion)
class DocumentIngestionAdmin(admin.ModelAdmin):
    list_display = (
        "document",
        "tenant",
        "status",
        "chunk_count",
        "embedding_model",
        "retry_count",
        "updated_at",
    )
    list_filter = ("status", "embedding_model")
    search_fields = ("document__original_name", "tenant__slug")
    readonly_fields = (
        "tenant",
        "chunk_count",
        "page_count",
        "embedding_model",
        "embedding_model_version",
        "embedding_dimension",
        "collection_name",
        "content_checksum",
        "metadata",
        "error_message",
        "retry_count",
        "started_at",
        "completed_at",
        "created_at",
        "updated_at",
    )


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = (
        "document",
        "chunk_index",
        "page_number",
        "char_count",
        "embedding_model",
    )
    list_filter = ("embedding_model",)
    search_fields = ("document__original_name", "chunk_id")
    # Chunk text is private document content; never show it in the admin list.
    readonly_fields = (
        "document",
        "chunk_id",
        "chunk_index",
        "page_number",
        "char_count",
        "content_hash",
        "metadata",
        "embedding_model",
        "created_at",
        "updated_at",
    )


@admin.register(IngestionDispatch)
class IngestionDispatchAdmin(admin.ModelAdmin):
    list_display = ("document", "status", "attempts", "dispatched_at", "updated_at")
    list_filter = ("status",)
    readonly_fields = (
        "document",
        "status",
        "attempts",
        "last_error",
        "dispatched_at",
        "created_at",
        "updated_at",
    )
