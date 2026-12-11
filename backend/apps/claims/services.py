import logging
import uuid
from decimal import Decimal, InvalidOperation

from django.db import IntegrityError, transaction
from rest_framework.exceptions import ValidationError

from .models import (
    Claim,
    ClaimDocument,
    ClaimNumberSequence,
    DocumentProcessingDispatch,
)
from .validators import validate_claim_document

logger = logging.getLogger("apps.claims.services")

ALLOWED_STATUS_TRANSITIONS = {
    Claim.Status.DRAFT: {Claim.Status.SUBMITTED},
    Claim.Status.SUBMITTED: {Claim.Status.UNDER_REVIEW, Claim.Status.REJECTED},
    Claim.Status.UNDER_REVIEW: {Claim.Status.APPROVED, Claim.Status.REJECTED},
    Claim.Status.APPROVED: {Claim.Status.PAID},
    Claim.Status.REJECTED: set(),
    Claim.Status.PAID: set(),
}


def _validate_claim_amount(claim_amount):
    try:
        amount = Decimal(claim_amount)
    except (InvalidOperation, TypeError, ValueError):
        raise ValidationError({"claim_amount": "Enter a valid amount."})

    if amount <= 0:
        raise ValidationError({"claim_amount": "Claim amount must be greater than zero."})

    return amount


def _next_claim_number(tenant):
    """Allocate the next claim number for ``tenant`` under a row lock."""
    ClaimNumberSequence.objects.get_or_create(tenant=tenant)
    sequence = ClaimNumberSequence.objects.select_for_update().get(tenant=tenant)
    sequence.last_value += 1
    sequence.save(update_fields=["last_value"])
    return f"CLM-{sequence.last_value:06d}"


def create_claim(*, tenant, user, claim_amount, idempotency_key=None):
    """
    Create a claim for ``user`` inside ``tenant``.

    * ``tenant`` and ``user`` always come from the resolved request context,
      never from client-supplied IDs.
    * Claim numbers are generated per tenant inside a transaction.
    * When ``idempotency_key`` is supplied, a repeated submission returns the
      original claim instead of creating a duplicate. Returns ``(claim, created)``.
    """
    claim_amount = _validate_claim_amount(claim_amount)
    idempotency_key = (idempotency_key or "").strip() or None

    try:
        with transaction.atomic():
            if idempotency_key:
                existing = Claim.objects.filter(
                    tenant=tenant,
                    customer=user,
                    idempotency_key=idempotency_key,
                ).first()
                if existing is not None:
                    return existing, False

            claim = Claim.objects.create(
                tenant=tenant,
                customer=user,
                created_by=user,
                updated_by=user,
                claim_number=_next_claim_number(tenant),
                claim_amount=claim_amount,
                idempotency_key=idempotency_key,
            )
            return claim, True
    except IntegrityError:
        # A concurrent request may have won the idempotency race.
        if idempotency_key:
            existing = Claim.objects.filter(
                tenant=tenant,
                customer=user,
                idempotency_key=idempotency_key,
            ).first()
            if existing is not None:
                return existing, False

        raise ValidationError(
            {"claim": "Claim could not be created because of a conflicting submission."}
        )


def update_claim_status(*, claim, new_status, user):
    """Apply a validated status transition and record who changed it."""
    if new_status == claim.status:
        raise ValidationError(
            {"status": f"Claim is already in '{claim.status}' status."}
        )

    allowed = ALLOWED_STATUS_TRANSITIONS.get(claim.status, set())
    if new_status not in allowed:
        allowed_display = ", ".join(sorted(allowed)) or "none"
        raise ValidationError(
            {
                "status": (
                    f"Invalid transition from {claim.status} to {new_status}. "
                    f"Allowed next statuses: {allowed_display}."
                )
            }
        )

    with transaction.atomic():
        claim.status = new_status
        claim.updated_by = user
        claim.save(update_fields=["status", "updated_by", "updated_at"])

    return claim


def add_claim_document(*, claim, user, uploaded_file):
    """
    Validate and store a document for ``claim``.

    File metadata is derived from the actual content; the client-supplied name
    is only kept for display and never used as the storage path.
    """
    validated = validate_claim_document(uploaded_file)

    document = ClaimDocument(
        claim=claim,
        uploaded_by=user,
        original_name=validated.original_name,
        mime_type=validated.mime_type,
        size=validated.size,
        status=ClaimDocument.Status.PENDING,
    )

    try:
        with transaction.atomic():
            document.file.save(
                f"{uuid.uuid4().hex}.{validated.extension}",
                uploaded_file,
                save=False,
            )
            document.save()

            # Transactional outbox row is committed together with the document.
            DocumentProcessingDispatch.objects.get_or_create(document=document)
            document_id = document.id
            transaction.on_commit(
                lambda: _dispatch_after_commit(document_id)
            )
    except Exception:
        # Files are not transactional: clean up if the DB write fails.
        if document.file and document.file.name:
            document.file.storage.delete(document.file.name)
        raise

    return document


def _dispatch_after_commit(document_id):
    """Publish the processing task only after the document transaction commits."""
    from .dispatch import dispatch_document_processing

    try:
        dispatch_document_processing(document_id)
    except Exception:  # pragma: no cover - defensive boundary
        # A committed document must never turn into a 500 merely because the
        # dispatch bookkeeping failed. The outbox row remains PENDING and the
        # periodic sweeper retries it.
        logger.exception(
            "document_processing_after_commit_dispatch_failed document_id=%s",
            document_id,
        )
