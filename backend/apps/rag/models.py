"""
RAG ingestion persistence.

``DocumentIngestion`` tracks the indexing lifecycle of a Phase 6 claim
document. ``DocumentChunk`` keeps the canonical chunk text in the relational
database (useful for reconciliation and future sparse retrieval), while the
embedding vectors live in Qdrant. ``IngestionDispatch`` is the transactional
outbox row that makes task publishing reliable.

Tenant ownership is never accepted from callers: it is always derived from the
parent claim (``document.claim.tenant``). The denormalized ``tenant`` column on
``DocumentIngestion`` is written server-side for efficient scoping.
"""

from django.db import models

from apps.tenants.managers import TenantManager


class DocumentIngestion(models.Model):
    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        PROCESSING = "PROCESSING", "Processing"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"

    document = models.OneToOneField(
        "claims.ClaimDocument",
        on_delete=models.CASCADE,
        related_name="ingestion",
    )
    # Derived server-side from document.claim.tenant; never client supplied.
    tenant = models.ForeignKey(
        "tenants.Tenant",
        on_delete=models.CASCADE,
        related_name="document_ingestions",
        editable=False,
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    chunk_count = models.PositiveIntegerField(default=0)
    page_count = models.PositiveIntegerField(default=0)
    embedding_model = models.CharField(max_length=255, blank=True, default="")
    embedding_model_version = models.CharField(
        max_length=255, blank=True, default=""
    )
    embedding_dimension = models.PositiveIntegerField(default=0)
    collection_name = models.CharField(max_length=255, blank=True, default="")
    # Hash of normalized pages + chunking/embedding configuration.
    content_checksum = models.CharField(max_length=64, blank=True, default="")
    metadata = models.JSONField(default=dict, blank=True)
    error_message = models.TextField(blank=True, default="")
    retry_count = models.PositiveIntegerField(default=0)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = TenantManager()

    class Meta:
        indexes = [
            models.Index(
                fields=["tenant", "status"],
                name="rag_ing_tenant_status_idx",
            ),
            models.Index(
                fields=["status", "created_at"],
                name="rag_ing_status_created_idx",
            ),
        ]

    def __str__(self):
        return f"Ingestion for document {self.document_id} ({self.status})"


class DocumentChunk(models.Model):
    """Canonical chunk text and metadata for one indexed document."""

    document = models.ForeignKey(
        "claims.ClaimDocument",
        on_delete=models.CASCADE,
        related_name="rag_chunks",
    )
    chunk_id = models.CharField(max_length=64)
    chunk_index = models.PositiveIntegerField()
    page_number = models.PositiveIntegerField()
    text = models.TextField()
    char_count = models.PositiveIntegerField(default=0)
    content_hash = models.CharField(max_length=64)
    metadata = models.JSONField(default=dict, blank=True)
    embedding_model = models.CharField(max_length=255, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["document", "chunk_id"],
                name="uniq_rag_doc_chunk_id",
            ),
        ]
        indexes = [
            models.Index(
                fields=["document", "page_number"],
                name="rag_chunk_doc_page_idx",
            ),
        ]
        ordering = ("chunk_index",)

    def __str__(self):
        return f"{self.document_id} chunk {self.chunk_index} p{self.page_number}"


class IngestionDispatch(models.Model):
    """
    Transactional-outbox row for RAG ingestion dispatch.

    Created in the same transaction as the ingestion record. A failed broker
    publish leaves the row ``PENDING`` so the periodic sweeper republishes it.
    """

    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        DISPATCHED = "DISPATCHED", "Dispatched"

    document = models.OneToOneField(
        "claims.ClaimDocument",
        on_delete=models.CASCADE,
        related_name="ingestion_dispatch",
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    attempts = models.PositiveIntegerField(default=0)
    last_error = models.CharField(max_length=255, blank=True, default="")
    dispatched_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(
                fields=["status", "created_at"],
                name="rag_dispatch_status_idx",
            ),
        ]

    def __str__(self):
        return f"Ingestion dispatch for document {self.document_id}"
