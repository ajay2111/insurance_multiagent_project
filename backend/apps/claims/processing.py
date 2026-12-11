import logging
import re
import time

from django.db import transaction
from django.db.models import F, Value
from django.db.models.functions import Greatest
from django.utils import timezone

from .extraction import (
    PermanentDocumentError,
    RetryableDocumentError,
    extract_document,
)
from .models import ClaimDocument, ClaimDocumentPage

logger = logging.getLogger("apps.claims.processing")

UNEXPECTED_ERROR_MESSAGE = "Document processing failed unexpectedly."
_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:[\\/]|/)[^\s]+")


def sanitize_error_message(message):
    """Flatten and strip filesystem paths from client-visible error text."""
    text = " ".join(str(message or "").split())
    text = _PATH_PATTERN.sub("[path]", text)
    return text[:1000]


def _context(document):
    claim = document.claim
    return {
        "document_id": document.id,
        "claim_id": claim.id,
        "tenant_id": claim.tenant_id,
    }


def _claim_for_processing(document_id, retry_count=0):
    """
    Atomically move a PENDING document to PROCESSING.

    The conditional ``UPDATE`` is safe on every database backend (SQLite does
    not implement ``SELECT ... FOR UPDATE``), so duplicate task deliveries can
    never both claim the same document.

    Returns ``(document, outcome)`` where outcome is one of ``claimed``,
    ``skipped`` or ``missing``. Documents that are already PROCESSING,
    COMPLETED or FAILED are skipped, which is what makes duplicate task
    delivery safe.
    """
    now = timezone.now()
    claimed = (
        ClaimDocument.objects.filter(
            pk=document_id, status=ClaimDocument.Status.PENDING
        ).update(
            status=ClaimDocument.Status.PROCESSING,
            processing_started_at=now,
            processing_completed_at=None,
            error_message="",
            # Keep the highest observed attempt number, even if an older
            # duplicate message with a lower retry counter arrives late.
            retry_count=Greatest(F("retry_count"), Value(max(retry_count, 0))),
            updated_at=now,
        )
    )

    document = (
        ClaimDocument.objects.select_related("claim", "claim__tenant")
        .filter(pk=document_id)
        .first()
    )
    if document is None:
        return None, "missing"

    if not claimed:
        return document, "skipped"

    return document, "claimed"


def _persist_extraction(document, result):
    with transaction.atomic():
        ClaimDocumentPage.objects.filter(document=document).delete()
        ClaimDocumentPage.objects.bulk_create(
            [
                ClaimDocumentPage(
                    document=document,
                    page_number=page.page_number,
                    text=page.text,
                    char_count=len(page.text),
                )
                for page in result.pages
            ],
            batch_size=500,
        )

        document.status = ClaimDocument.Status.COMPLETED
        document.page_count = len(result.pages)
        document.metadata = result.metadata
        document.error_message = ""
        document.processing_completed_at = timezone.now()
        document.save(
            update_fields=[
                "status",
                "page_count",
                "metadata",
                "error_message",
                "processing_completed_at",
                "updated_at",
            ]
        )

        # Phase 7: schedule RAG ingestion in the same transaction. The outbox
        # row commits with the document and the task is published only after
        # commit. Ingestion failures must never break document processing.
        try:
            from apps.rag.dispatch import schedule_document_ingestion

            schedule_document_ingestion(document)
        except Exception:  # pragma: no cover - defensive integration boundary
            logger.exception(
                "rag_ingestion_schedule_failed document_id=%s", document.pk
            )


def _reset_for_retry(document, message):
    try:
        ClaimDocument.objects.filter(pk=document.pk).update(
            status=ClaimDocument.Status.PENDING,
            error_message=sanitize_error_message(message),
            updated_at=timezone.now(),
        )
    except Exception:  # pragma: no cover - only when the DB itself is unavailable
        logger.exception(
            "claim_document_retry_reset_failed document_id=%s", document.pk
        )


def process_claim_document(document_id, retry_count=0):
    """
    Process one document by ID.

    The document ID fully determines the tenant (resolved from the database),
    so tasks never accept tenant IDs from outside. Raises typed errors so the
    Celery task can decide between retry and permanent failure.
    """
    document, outcome = _claim_for_processing(document_id, retry_count=retry_count)
    if outcome == "missing":
        logger.warning("claim_document_missing document_id=%s", document_id)
        return {"document_id": document_id, "status": "MISSING"}

    if outcome == "skipped":
        logger.info(
            "claim_document_skipped document_id=%s status=%s",
            document_id,
            document.status,
        )
        return {
            "document_id": document_id,
            "status": "SKIPPED",
            "current_status": document.status,
        }

    context = _context(document)
    started = time.monotonic()

    try:
        try:
            file_path = document.file.path
        except (ValueError, AttributeError) as exc:
            raise PermanentDocumentError("Document file is missing.") from exc

        result = extract_document(file_path, document.mime_type)
        _persist_extraction(document, result)
    except PermanentDocumentError as exc:
        logger.warning(
            "claim_document_failed document_id=%s claim_id=%s tenant_id=%s "
            "retry=%s error=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            document.retry_count,
            sanitize_error_message(exc),
        )
        raise
    except RetryableDocumentError as exc:
        _reset_for_retry(document, str(exc) or UNEXPECTED_ERROR_MESSAGE)
        logger.warning(
            "claim_document_retry document_id=%s claim_id=%s tenant_id=%s "
            "retry=%s error=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            document.retry_count,
            sanitize_error_message(exc),
        )
        raise
    except Exception as exc:
        # Persist a sanitized message and make the document eligible for retry.
        _reset_for_retry(document, UNEXPECTED_ERROR_MESSAGE)
        logger.exception(
            "claim_document_retry document_id=%s claim_id=%s tenant_id=%s retry=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            document.retry_count,
        )
        raise RetryableDocumentError(UNEXPECTED_ERROR_MESSAGE) from exc

    duration_ms = (time.monotonic() - started) * 1000
    logger.info(
        "claim_document_completed document_id=%s claim_id=%s tenant_id=%s "
        "pages=%s duration_ms=%.2f retry=%s",
        context["document_id"],
        context["claim_id"],
        context["tenant_id"],
        len(result.pages),
        duration_ms,
        document.retry_count,
    )

    return {
        "document_id": document_id,
        "status": ClaimDocument.Status.COMPLETED,
        "pages": len(result.pages),
    }


def mark_document_failed(document_id, message):
    """Persist a failed (terminal) processing state with a sanitized message."""
    sanitized = sanitize_error_message(message) or "Document processing failed."
    updated = (
        ClaimDocument.objects.filter(pk=document_id)
        .exclude(status=ClaimDocument.Status.COMPLETED)
        .update(
            status=ClaimDocument.Status.FAILED,
            processing_completed_at=timezone.now(),
            error_message=sanitized,
            updated_at=timezone.now(),
        )
    )
    logger.warning(
        "claim_document_marked_failed document_id=%s updated=%s error=%s",
        document_id,
        updated,
        sanitized,
    )
    return updated
