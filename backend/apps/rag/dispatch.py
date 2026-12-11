"""
Ingestion dispatch and recovery.

Mirrors the Phase 6 transactional-outbox pattern: the ingestion row and outbox
row are written in the same transaction as the document, and the Celery task is
published only after commit. A periodic sweeper republishes pending outbox rows
and reconciles completed documents that have no ingestion record.
"""

import logging
from datetime import timedelta

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.utils import timezone

from apps.claims.models import ClaimDocument

from .models import DocumentIngestion, IngestionDispatch

logger = logging.getLogger("apps.rag.dispatch")

DISPATCH_ERROR_MESSAGE = "Message broker publish failed."
STALE_INGESTION_MESSAGE = "Ingestion timed out; scheduled for retry."
STALE_INGESTION_FAILED_MESSAGE = "Ingestion timed out after maximum attempts."


def dispatch_ingestion_processing(document_id, force=False):
    """
    Publish the ingestion task and update the outbox row.

    Returns ``True`` when a message was published. Broker failures leave the row
    ``PENDING`` for the sweeper.
    """
    from .tasks import ingest_document as ingest_task  # local import avoids cycle

    dispatch = (
        IngestionDispatch.objects.filter(document_id=document_id)
        .only("id", "status")
        .first()
    )
    if dispatch is None:
        return False
    if (
        dispatch.status == IngestionDispatch.Status.DISPATCHED
        and not force
    ):
        return False

    try:
        ingest_task.delay(document_id, force=force)
    except Exception:
        try:
            IngestionDispatch.objects.filter(pk=dispatch.pk).update(
                attempts=F("attempts") + 1,
                last_error=DISPATCH_ERROR_MESSAGE,
                updated_at=timezone.now(),
            )
        except Exception:  # pragma: no cover - DB unavailable
            logger.exception(
                "rag_ingestion_dispatch_state_update_failed document_id=%s",
                document_id,
            )
        logger.exception(
            "rag_ingestion_dispatch_failed document_id=%s", document_id
        )
        return False

    try:
        IngestionDispatch.objects.filter(pk=dispatch.pk).update(
            status=IngestionDispatch.Status.DISPATCHED,
            attempts=F("attempts") + 1,
            dispatched_at=timezone.now(),
            last_error="",
            updated_at=timezone.now(),
        )
    except Exception:  # pragma: no cover - DB unavailable after publish
        # The message is already on the broker. Leaving the row PENDING makes
        # the sweeper republish it; duplicate ingestion is harmless.
        logger.exception(
            "rag_ingestion_dispatch_state_update_failed document_id=%s",
            document_id,
        )
        return True

    logger.info("rag_ingestion_dispatched document_id=%s", document_id)
    return True


def schedule_document_ingestion(document, force=False):
    """
    Create ingestion/outbox rows and schedule publishing after commit.

    Called from the Phase 6 processing transaction. Failures here must never
    break document processing; the reconciler will pick the document up later.
    """
    if not getattr(settings, "RAG_AUTO_INGEST", True):
        return None

    try:
        tenant = document.claim.tenant
        ingestion, _ = DocumentIngestion.objects.get_or_create(
            document=document, defaults={"tenant": tenant}
        )
        if ingestion.tenant_id != tenant.id:
            logger.error(
                "rag_ingestion_tenant_mismatch document_id=%s", document.id
            )
            return None

        dispatch, _ = IngestionDispatch.objects.get_or_create(document=document)
        now = timezone.now()

        if force:
            DocumentIngestion.objects.filter(
                pk=ingestion.pk,
                status=DocumentIngestion.Status.COMPLETED,
            ).update(
                status=DocumentIngestion.Status.PENDING, updated_at=now
            )
            IngestionDispatch.objects.filter(pk=dispatch.pk).update(
                status=IngestionDispatch.Status.PENDING, updated_at=now
            )

        document_id = document.id
        transaction.on_commit(
            lambda: dispatch_ingestion_processing(document_id, force=force)
        )
        return ingestion
    except Exception:  # pragma: no cover - defensive integration boundary
        logger.exception(
            "rag_ingestion_schedule_failed document_id=%s", document.id
        )
        return None


def dispatch_pending_ingestions(limit=100):
    """Periodic outbox sweeper: republish ingestion rows stuck in PENDING."""
    rows = list(
        IngestionDispatch.objects.filter(
            status=IngestionDispatch.Status.PENDING
        ).order_by("created_at")[: max(int(limit), 1)]
    )

    published = 0
    for row in rows:
        ingestion = DocumentIngestion.objects.filter(
            document_id=row.document_id
        ).only("status").first()
        if ingestion and ingestion.status == DocumentIngestion.Status.COMPLETED:
            IngestionDispatch.objects.filter(pk=row.pk).update(
                status=IngestionDispatch.Status.DISPATCHED,
                last_error="",
                dispatched_at=timezone.now(),
                updated_at=timezone.now(),
            )
            continue
        if dispatch_ingestion_processing(row.document_id):
            published += 1

    if rows:
        logger.info(
            "rag_ingestion_dispatch_sweep candidates=%s published=%s",
            len(rows),
            published,
        )
    return {"candidates": len(rows), "published": published}


def reconcile_completed_documents(limit=100):
    """
    Create ingestion/outbox rows for completed documents missing them.

    This closes the gap between document processing and ingestion scheduling
    (for example a process crash immediately after the document commit).
    """
    limit = max(int(limit), 1)

    missing_ingestions = (
        ClaimDocument.objects.filter(
            status=ClaimDocument.Status.COMPLETED,
            ingestion__isnull=True,
        )
        .select_related("claim")
        .order_by("id")[:limit]
    )

    created = 0
    for document in missing_ingestions:
        try:
            with transaction.atomic():
                DocumentIngestion.objects.get_or_create(
                    document=document,
                    defaults={"tenant": document.claim.tenant},
                )
                IngestionDispatch.objects.get_or_create(document=document)
            created += 1
        except Exception:  # pragma: no cover - defensive
            logger.exception(
                "rag_ingestion_reconcile_row_failed document_id=%s", document.id
            )

    # Re-create outbox rows lost independently of the ingestion row.
    missing_dispatches = DocumentIngestion.objects.filter(
        status__in=[
            DocumentIngestion.Status.PENDING,
            DocumentIngestion.Status.FAILED,
        ],
        document__ingestion_dispatch__isnull=True,
    ).order_by("id")[:limit]
    for ingestion in missing_dispatches:
        try:
            IngestionDispatch.objects.get_or_create(
                document_id=ingestion.document_id
            )
            created += 1
        except Exception:  # pragma: no cover - defensive
            logger.exception(
                "rag_ingestion_reconcile_dispatch_failed document_id=%s",
                ingestion.document_id,
            )

    if created:
        logger.info("rag_ingestion_reconciled created=%s", created)
    return {"created": created}


def recover_stale_ingestions(limit=100):
    """
    Return ingestion rows stuck in PROCESSING after a worker crash.

    ``acks_late`` redelivers the message, but the redelivered task skips rows
    already marked PROCESSING. This sweeper requeues them once their processing
    window has expired, up to the configured retry budget.
    """
    timeout_seconds = getattr(settings, "RAG_INGESTION_STALE_SECONDS", 1800)
    max_retries = getattr(settings, "RAG_INGESTION_MAX_RETRIES", 3)
    cutoff = timezone.now() - timedelta(seconds=timeout_seconds)

    candidates = list(
        DocumentIngestion.objects.filter(
            status=DocumentIngestion.Status.PROCESSING,
            started_at__lt=cutoff,
        )
        .only("pk", "retry_count", "document_id")
        .order_by("started_at")[: max(int(limit), 1)]
    )

    recovered = 0
    failed = 0
    for candidate in candidates:
        now = timezone.now()
        with transaction.atomic():
            filters = {
                "pk": candidate.pk,
                "status": DocumentIngestion.Status.PROCESSING,
                "started_at__lt": cutoff,
            }

            if candidate.retry_count >= max_retries:
                updated = DocumentIngestion.objects.filter(**filters).update(
                    status=DocumentIngestion.Status.FAILED,
                    completed_at=now,
                    error_message=STALE_INGESTION_FAILED_MESSAGE,
                    updated_at=now,
                )
                if updated:
                    IngestionDispatch.objects.filter(
                        document_id=candidate.document_id
                    ).update(
                        status=IngestionDispatch.Status.DISPATCHED,
                        last_error=STALE_INGESTION_FAILED_MESSAGE,
                    )
                    failed += 1
                continue

            updated = DocumentIngestion.objects.filter(**filters).update(
                status=DocumentIngestion.Status.PENDING,
                retry_count=F("retry_count") + 1,
                error_message=STALE_INGESTION_MESSAGE,
                completed_at=None,
                updated_at=now,
            )
            if not updated:
                continue

            IngestionDispatch.objects.update_or_create(
                document_id=candidate.document_id,
                defaults={
                    "status": IngestionDispatch.Status.PENDING,
                    "last_error": STALE_INGESTION_MESSAGE,
                },
            )
        recovered += 1
        logger.warning(
            "rag_ingestion_stale_recovered document_id=%s timeout_seconds=%s",
            candidate.document_id,
            timeout_seconds,
        )

    if candidates:
        logger.warning(
            "rag_ingestion_stale_sweep candidates=%s recovered=%s failed=%s",
            len(candidates),
            recovered,
            failed,
        )

    return {
        "candidates": len(candidates),
        "recovered": recovered,
        "failed": failed,
    }
