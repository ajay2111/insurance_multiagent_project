import logging
import time

from django.conf import settings

from config.celery import celery_app

from . import processing as processing_service
from .extraction import PermanentDocumentError, RetryableDocumentError

logger = logging.getLogger("apps.claims.tasks")

MAX_RETRIES = getattr(settings, "CLAIM_DOCUMENT_MAX_RETRIES", 3)
MAX_RETRY_COUNTDOWN = 300


def retry_countdown(retry_number):
    """Exponential backoff: base * 2**retry, capped."""
    base = getattr(settings, "CLAIM_DOCUMENT_RETRY_BACKOFF", 5)
    return min(base * (2 ** max(retry_number, 0)), MAX_RETRY_COUNTDOWN)


@celery_app.task(
    bind=True,
    name="claims.process_document",
    max_retries=MAX_RETRIES,
    acks_late=True,
)
def process_claim_document(self, document_id):
    """
    Extract text from one claim document.

    At-least-once delivery is safe because the processing service only acts on
    PENDING documents (duplicates are skipped) and page persistence is
    idempotent (delete + insert inside one transaction).
    """
    task_id = self.request.id
    started = time.monotonic()

    try:
        result = processing_service.process_claim_document(
            document_id, retry_count=self.request.retries
        )
    except PermanentDocumentError as exc:
        processing_service.mark_document_failed(document_id, str(exc))
        logger.warning(
            "claim_document_task_failed task_id=%s document_id=%s retries=%s "
            "duration_ms=%.2f error=%s",
            task_id,
            document_id,
            self.request.retries,
            (time.monotonic() - started) * 1000,
            processing_service.sanitize_error_message(exc),
        )
        return {"document_id": document_id, "status": "FAILED", "retryable": False}

    except RetryableDocumentError as exc:
        retries = self.request.retries
        if retries >= self.max_retries:
            processing_service.mark_document_failed(document_id, str(exc))
            logger.error(
                "claim_document_task_retries_exhausted task_id=%s document_id=%s "
                "retries=%s duration_ms=%.2f",
                task_id,
                document_id,
                retries,
                (time.monotonic() - started) * 1000,
            )
            return {
                "document_id": document_id,
                "status": "FAILED",
                "retries": retries,
            }

        countdown = retry_countdown(retries)
        logger.warning(
            "claim_document_task_retrying task_id=%s document_id=%s retries=%s "
            "countdown=%s",
            task_id,
            document_id,
            retries,
            countdown,
        )
        raise self.retry(exc=exc, countdown=countdown)

    logger.info(
        "claim_document_task_finished task_id=%s document_id=%s status=%s "
        "duration_ms=%.2f retries=%s",
        task_id,
        document_id,
        result.get("status"),
        (time.monotonic() - started) * 1000,
        self.request.retries,
    )
    return result


@celery_app.task(name="claims.dispatch_pending_documents")
def dispatch_pending_documents(limit=100):
    """Periodic outbox sweeper: republish dispatch rows stuck in PENDING."""
    from .dispatch import dispatch_pending

    return dispatch_pending(limit=limit)


@celery_app.task(name="claims.recover_stale_documents")
def recover_stale_documents(limit=100):
    """Periodic recovery for documents left PROCESSING by a crashed worker."""
    from .dispatch import dispatch_pending, recover_stale_processing

    recovered = recover_stale_processing(limit=limit)
    dispatched = dispatch_pending(limit=limit)
    return {"recovery": recovered, "dispatch": dispatched}
