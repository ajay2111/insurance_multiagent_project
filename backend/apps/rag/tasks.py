"""Celery tasks for RAG ingestion."""

import logging
import time

from django.conf import settings

from config.celery import celery_app

from . import services
from .errors import (
    PermanentIngestionError,
    RetryableIngestionError,
    sanitize_error_message,
)

logger = logging.getLogger("apps.rag.tasks")

MAX_RETRIES = getattr(settings, "RAG_INGESTION_MAX_RETRIES", 3)
MAX_RETRY_COUNTDOWN = 300


def retry_countdown(retry_number):
    """Exponential backoff: base * 2**retry, capped."""
    base = getattr(settings, "RAG_INGESTION_RETRY_BACKOFF", 5)
    return min(base * (2 ** max(retry_number, 0)), MAX_RETRY_COUNTDOWN)


@celery_app.task(
    bind=True,
    name="rag.ingest_document",
    acks_late=True,
)
def ingest_document(self, document_id, force=False):
    """
    Ingest one Phase 6 document into the vector index.

    At-least-once delivery is safe: the ingestion service claims rows with a
    conditional UPDATE, chunk IDs are stable, and Qdrant upserts are idempotent.
    """
    task_id = self.request.id
    started = time.monotonic()

    try:
        result = services.ingest_document(document_id, force=force)
    except PermanentIngestionError as exc:
        services.mark_ingestion_failed(document_id, str(exc))
        logger.warning(
            "rag_ingestion_task_failed task_id=%s document_id=%s retries=%s "
            "duration_ms=%.2f error=%s",
            task_id,
            document_id,
            self.request.retries,
            (time.monotonic() - started) * 1000,
            sanitize_error_message(exc),
        )
        return {
            "document_id": document_id,
            "status": "FAILED",
            "retryable": False,
        }
    except RetryableIngestionError as exc:
        if self.request.retries >= MAX_RETRIES + 2:
            services.mark_ingestion_failed(
                document_id, "Document ingestion retries exhausted."
            )
            logger.error(
                "rag_ingestion_task_retries_exhausted task_id=%s document_id=%s "
                "retries=%s",
                task_id,
                document_id,
                self.request.retries,
            )
            return {"document_id": document_id, "status": "FAILED"}

        countdown = retry_countdown(self.request.retries)
        logger.warning(
            "rag_ingestion_task_retrying task_id=%s document_id=%s retries=%s "
            "countdown=%s error=%s",
            task_id,
            document_id,
            self.request.retries,
            countdown,
            sanitize_error_message(exc),
        )
        raise self.retry(exc=exc, countdown=countdown)

    logger.info(
        "rag_ingestion_task_finished task_id=%s document_id=%s status=%s "
        "duration_ms=%.2f retries=%s",
        task_id,
        document_id,
        result.get("status"),
        (time.monotonic() - started) * 1000,
        self.request.retries,
    )
    return result


@celery_app.task(name="rag.dispatch_pending_ingestions")
def dispatch_pending_ingestions(limit=100):
    """Periodic outbox sweeper for ingestion messages."""
    from .dispatch import dispatch_pending_ingestions as sweep

    return sweep(limit=limit)


@celery_app.task(name="rag.reconcile_ingestions")
def reconcile_ingestions(limit=100):
    """Periodic reconciliation between document processing and ingestion."""
    from .dispatch import dispatch_pending_ingestions as sweep
    from .dispatch import reconcile_completed_documents

    reconciled = reconcile_completed_documents(limit=limit)
    dispatched = sweep(limit=limit)
    return {"reconcile": reconciled, "dispatch": dispatched}


@celery_app.task(name="rag.recover_stale_ingestions")
def recover_stale_ingestions(limit=100):
    """Periodic recovery for ingestion rows left PROCESSING by a crash."""
    from .dispatch import (
        dispatch_pending_ingestions as sweep,
        recover_stale_ingestions as recover,
    )

    recovered = recover(limit=limit)
    dispatched = sweep(limit=limit)
    return {"recovery": recovered, "dispatch": dispatched}
