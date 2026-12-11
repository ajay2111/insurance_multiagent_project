import logging
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from .models import ClaimDocument, DocumentProcessingDispatch

logger = logging.getLogger("apps.claims.dispatch")

DISPATCH_ERROR_MESSAGE = "Message broker publish failed."
STALE_PROCESSING_ERROR = "Processing timed out; scheduled for retry."
STALE_PROCESSING_FAILED = "Processing timed out after maximum attempts."


def dispatch_document_processing(document_id):
    """
    Publish the processing task for a document and update the outbox row.

    Returns ``True`` when the message was published. Broker failures leave the
    outbox row PENDING so the periodic sweeper can retry it later.
    """
    from .tasks import process_claim_document  # local import avoids cycles

    dispatch = (
        DocumentProcessingDispatch.objects.filter(document_id=document_id)
        .only("id", "status")
        .first()
    )
    if dispatch is None:
        return False
    if dispatch.status == DocumentProcessingDispatch.Status.DISPATCHED:
        return True

    try:
        process_claim_document.delay(document_id)
    except Exception:
        try:
            DocumentProcessingDispatch.objects.filter(pk=dispatch.pk).update(
                attempts=F("attempts") + 1,
                last_error=DISPATCH_ERROR_MESSAGE,
            )
        except Exception:  # pragma: no cover - DB unavailable
            logger.exception(
                "document_processing_dispatch_state_update_failed document_id=%s",
                document_id,
            )
        logger.exception(
            "document_processing_dispatch_failed document_id=%s", document_id
        )
        return False

    try:
        DocumentProcessingDispatch.objects.filter(pk=dispatch.pk).update(
            status=DocumentProcessingDispatch.Status.DISPATCHED,
            attempts=F("attempts") + 1,
            dispatched_at=timezone.now(),
            last_error="",
        )
    except Exception:  # pragma: no cover - DB unavailable after a publish
        # The message is already on the broker. Leaving the row PENDING makes
        # the sweeper republish it; duplicate processing is harmless.
        logger.exception(
            "document_processing_dispatch_state_update_failed document_id=%s",
            document_id,
        )
        return True

    logger.info("document_processing_dispatched document_id=%s", document_id)
    return True


def recover_stale_processing(limit=100):
    """
    Return documents stuck in PROCESSING after a worker crash to PENDING.

    The broker redelivers a crashed worker's message immediately, but the
    redelivered task correctly skips a document that is still marked
    PROCESSING. This sweeper detects documents whose processing window has
    expired and requeues them through the outbox.
    """
    timeout_seconds = getattr(
        settings, "CLAIM_DOCUMENT_STALE_PROCESSING_SECONDS", 900
    )
    max_retries = getattr(settings, "CLAIM_DOCUMENT_MAX_RETRIES", 3)
    cutoff = timezone.now() - timedelta(seconds=timeout_seconds)

    candidates = list(
        ClaimDocument.objects.filter(
            status=ClaimDocument.Status.PROCESSING,
            processing_started_at__lt=cutoff,
        )
        .only("pk", "retry_count")
        .order_by("processing_started_at")[:limit]
    )

    recovered = 0
    failed = 0
    for candidate in candidates:
        document_id = candidate.pk
        with transaction.atomic():
            filters = {
                "pk": document_id,
                "status": ClaimDocument.Status.PROCESSING,
                "processing_started_at__lt": cutoff,
            }

            if candidate.retry_count >= max_retries:
                updated = ClaimDocument.objects.filter(**filters).update(
                    status=ClaimDocument.Status.FAILED,
                    processing_completed_at=timezone.now(),
                    error_message=STALE_PROCESSING_FAILED,
                    updated_at=timezone.now(),
                )
                if updated:
                    DocumentProcessingDispatch.objects.filter(
                        document_id=document_id
                    ).update(
                        status=DocumentProcessingDispatch.Status.DISPATCHED,
                        last_error=STALE_PROCESSING_FAILED,
                    )
                    failed += 1
                    logger.error(
                        "claim_document_stale_exhausted document_id=%s retries=%s",
                        document_id,
                        candidate.retry_count,
                    )
                continue

            updated = ClaimDocument.objects.filter(**filters).update(
                status=ClaimDocument.Status.PENDING,
                processing_started_at=None,
                processing_completed_at=None,
                error_message=STALE_PROCESSING_ERROR,
                retry_count=F("retry_count") + 1,
                updated_at=timezone.now(),
            )
            if not updated:
                continue

            DocumentProcessingDispatch.objects.update_or_create(
                document_id=document_id,
                defaults={
                    "status": DocumentProcessingDispatch.Status.PENDING,
                    "last_error": STALE_PROCESSING_ERROR,
                },
            )
        recovered += 1
        logger.warning(
            "claim_document_stale_recovered document_id=%s timeout_seconds=%s",
            document_id,
            timeout_seconds,
        )

    if candidates:
        logger.warning(
            "claim_document_stale_sweep candidates=%s recovered=%s failed=%s",
            len(candidates),
            recovered,
            failed,
        )

    return {
        "candidates": len(candidates),
        "recovered": recovered,
        "failed": failed,
    }


def dispatch_pending(limit=100):
    """Republish outbox rows that were never confirmed (sweeper entry point)."""
    document_ids = list(
        DocumentProcessingDispatch.objects.filter(
            status=DocumentProcessingDispatch.Status.PENDING
        )
        .order_by("created_at")
        .values_list("document_id", flat=True)[:limit]
    )

    dispatched = sum(
        1 for document_id in document_ids if dispatch_document_processing(document_id)
    )

    if document_ids:
        logger.info(
            "document_processing_sweep attempted=%s dispatched=%s",
            len(document_ids),
            dispatched,
        )

    return {"attempted": len(document_ids), "dispatched": dispatched}
