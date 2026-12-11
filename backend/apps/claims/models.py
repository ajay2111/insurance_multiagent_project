import uuid
from pathlib import Path

from django.conf import settings
from django.db import models

from apps.tenants.managers import TenantManager


def claim_document_upload_to(instance, filename):
    """Private, non-guessable storage path for claim documents."""
    return (
        f"claims/{instance.claim.tenant_id}/{instance.claim_id}/"
        f"{uuid.uuid4().hex}{Path(filename).suffix.lower()}"
    )


class ClaimNumberSequence(models.Model):
    """Per-tenant counter used to generate human-friendly claim numbers."""

    tenant = models.OneToOneField(
        "tenants.Tenant",
        primary_key=True,
        on_delete=models.CASCADE,
        related_name="claim_number_sequence",
    )
    last_value = models.PositiveIntegerField(default=0)

    def __str__(self):
        return f"{self.tenant} -> {self.last_value}"


class Claim(models.Model):
    class Status(models.TextChoices):
        DRAFT = "DRAFT", "Draft"
        SUBMITTED = "SUBMITTED", "Submitted"
        UNDER_REVIEW = "UNDER_REVIEW", "Under Review"
        APPROVED = "APPROVED", "Approved"
        REJECTED = "REJECTED", "Rejected"
        PAID = "PAID", "Paid"

    tenant = models.ForeignKey(
        "tenants.Tenant",
        on_delete=models.CASCADE,
        related_name="claims",
    )
    customer = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="claims",
    )
    claim_number = models.CharField(max_length=100)
    claim_amount = models.DecimalField(max_digits=12, decimal_places=2)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.SUBMITTED,
    )
    # Audit trail: who created/updated the claim (may differ from the customer).
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="created_claims",
    )
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="updated_claims",
    )
    # Optional client-supplied key to make claim submission idempotent.
    idempotency_key = models.CharField(max_length=64, null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = TenantManager()

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["tenant", "claim_number"],
                name="unique_claim_number_per_tenant",
            ),
            models.UniqueConstraint(
                fields=["tenant", "customer", "idempotency_key"],
                condition=models.Q(idempotency_key__isnull=False),
                name="unique_claim_idempotency_key",
            ),
        ]
        indexes = [
            models.Index(
                fields=["tenant", "status"],
                name="claim_tenant_status_idx",
            ),
            models.Index(
                fields=["tenant", "created_at"],
                name="claim_tenant_created_idx",
            ),
            models.Index(
                fields=["tenant", "customer"],
                name="claim_tenant_customer_idx",
            ),
        ]

    def __str__(self):
        return self.claim_number


class ClaimDocument(models.Model):
    """
    Document attached to a claim.

    Deliberately has no tenant field: the tenant always comes from the parent
    claim, so a client can never upload a document into another tenant.
    """

    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        PROCESSING = "PROCESSING", "Processing"
        COMPLETED = "COMPLETED", "Completed"
        FAILED = "FAILED", "Failed"

    claim = models.ForeignKey(
        Claim,
        on_delete=models.CASCADE,
        related_name="documents",
    )
    file = models.FileField(upload_to=claim_document_upload_to)
    # Metadata is always derived server-side from the actual upload.
    original_name = models.CharField(max_length=255, blank=True)
    mime_type = models.CharField(max_length=100, blank=True)
    size = models.PositiveBigIntegerField(default=0)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="uploaded_claim_documents",
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)
    # Processing metadata (always written server-side).
    page_count = models.PositiveIntegerField(default=0)
    metadata = models.JSONField(default=dict, blank=True)
    processing_started_at = models.DateTimeField(null=True, blank=True)
    processing_completed_at = models.DateTimeField(null=True, blank=True)
    retry_count = models.PositiveIntegerField(default=0)
    error_message = models.TextField(blank=True, default="")

    class Meta:
        indexes = [
            models.Index(
                fields=["claim", "created_at"],
                name="claimdoc_claim_created_idx",
            ),
            models.Index(
                fields=["status", "created_at"],
                name="claimdoc_status_created_idx",
            ),
        ]

    @property
    def tenant(self):
        return self.claim.tenant

    def __str__(self):
        return f"Document for {self.claim.claim_number}"


class ClaimDocumentPage(models.Model):
    """Page-level text extracted from a claim document."""

    document = models.ForeignKey(
        ClaimDocument,
        on_delete=models.CASCADE,
        related_name="pages",
    )
    page_number = models.PositiveIntegerField()
    text = models.TextField(blank=True)
    char_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["document", "page_number"],
                name="unique_document_page_number",
            ),
        ]
        ordering = ("page_number",)

    def __str__(self):
        return f"{self.document_id} p{self.page_number}"


class DocumentProcessingDispatch(models.Model):
    """
    Transactional-outbox row for document processing dispatch.

    Created in the same database transaction as the document, so a committed
    document always has a dispatch record. If publishing to the broker fails
    after commit, the record stays PENDING and the periodic sweeper republishes
    it.
    """

    class Status(models.TextChoices):
        PENDING = "PENDING", "Pending"
        DISPATCHED = "DISPATCHED", "Dispatched"

    document = models.OneToOneField(
        ClaimDocument,
        on_delete=models.CASCADE,
        related_name="dispatch",
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )
    attempts = models.PositiveIntegerField(default=0)
    last_error = models.CharField(max_length=255, blank=True)
    dispatched_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        indexes = [
            models.Index(
                fields=["status", "created_at"],
                name="docdispatch_status_created_idx",
            ),
        ]

    def __str__(self):
        return f"Dispatch for document {self.document_id}"
