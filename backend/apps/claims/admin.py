from django.contrib import admin

from .models import (
    Claim,
    ClaimDocument,
    ClaimDocumentPage,
    ClaimNumberSequence,
    DocumentProcessingDispatch,
)


class ClaimDocumentInline(admin.TabularInline):
    model = ClaimDocument
    extra = 0
    fields = (
        "file",
        "original_name",
        "mime_type",
        "size",
        "status",
        "uploaded_by",
        "created_at",
    )
    readonly_fields = ("created_at",)


@admin.register(Claim)
class ClaimAdmin(admin.ModelAdmin):
    list_display = (
        "claim_number",
        "tenant",
        "customer",
        "claim_amount",
        "status",
        "created_at",
    )
    list_filter = ("status", "tenant")
    search_fields = (
        "claim_number",
        "customer__email",
        "tenant__name",
        "tenant__slug",
    )
    autocomplete_fields = ("tenant", "customer", "created_by", "updated_by")
    readonly_fields = ("created_at", "updated_at")
    inlines = (ClaimDocumentInline,)


@admin.register(ClaimDocument)
class ClaimDocumentAdmin(admin.ModelAdmin):
    list_display = (
        "claim",
        "original_name",
        "mime_type",
        "size",
        "status",
        "retry_count",
        "created_at",
    )
    list_filter = ("status", "mime_type")
    search_fields = ("claim__claim_number", "original_name")
    autocomplete_fields = ("claim",)
    readonly_fields = (
        "created_at",
        "updated_at",
        "original_name",
        "mime_type",
        "size",
        "processing_started_at",
        "processing_completed_at",
        "retry_count",
        "page_count",
        "metadata",
        "error_message",
    )


@admin.register(ClaimDocumentPage)
class ClaimDocumentPageAdmin(admin.ModelAdmin):
    list_display = ("document", "page_number", "char_count", "created_at")
    search_fields = ("document__claim__claim_number",)
    readonly_fields = ("created_at",)


@admin.register(DocumentProcessingDispatch)
class DocumentProcessingDispatchAdmin(admin.ModelAdmin):
    list_display = (
        "document",
        "status",
        "attempts",
        "dispatched_at",
        "created_at",
    )
    list_filter = ("status",)
    readonly_fields = ("created_at", "updated_at", "dispatched_at")


@admin.register(ClaimNumberSequence)
class ClaimNumberSequenceAdmin(admin.ModelAdmin):
    list_display = ("tenant", "last_value")
    search_fields = ("tenant__name", "tenant__slug")
