"""
RAG ingestion service.

Pipeline: Phase 6 pages -> loader -> cleaned normalized text -> page-aware
chunks -> embeddings -> Qdrant upsert -> relational chunk/status persistence.

The document ID is the only input. Tenant ownership is resolved from
``document.claim.tenant`` and is never accepted from a caller, an API client or
an LLM.
"""

import hashlib
import json
import logging
import time
import uuid

from django.conf import settings
from django.db import DatabaseError, transaction
from django.db.models import F
from django.utils import timezone

from apps.claims.models import ClaimDocument

from .chunking import ChunkingConfig, build_document_chunks
from .embeddings import BaseEmbeddingProvider, get_embedding_provider
from .errors import (
    EmbeddingError,
    PermanentIngestionError,
    RetryableIngestionError,
    VectorStoreError,
    sanitize_error_message,
)
from .loaders import SourceDocument, SourcePage, get_loader
from .models import DocumentChunk, DocumentIngestion, IngestionDispatch
from .vectorstore import VectorPoint, get_vector_store

logger = logging.getLogger("apps.rag.ingestion")

UNEXPECTED_INGESTION_MESSAGE = "Document ingestion failed unexpectedly."
RETRIES_EXHAUSTED_MESSAGE = "Document ingestion retries exhausted."


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _chunking_config():
    return ChunkingConfig(
        chunk_size=getattr(settings, "RAG_CHUNK_SIZE", 1000),
        chunk_overlap=getattr(settings, "RAG_CHUNK_OVERLAP", 150),
    )


def _source_from_document(document):
    pages = tuple(
        SourcePage(page_number=page.page_number, text=page.text)
        for page in document.pages.order_by("page_number")
    )
    try:
        file_path = document.file.path
    except (ValueError, AttributeError, NotImplementedError):
        file_path = None

    return SourceDocument(
        document_id=document.id,
        claim_id=document.claim_id,
        tenant_id=str(document.claim.tenant_id),
        mime_type=document.mime_type,
        original_name=document.original_name,
        file_path=file_path,
        pages=pages,
    )


def _checksum(pages, config, provider, dimension):
    material = {
        "pages": [[page.page_number, page.text] for page in pages],
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": provider.model_name,
        "embedding_version": provider.model_version,
        "embedding_dimension": dimension,
    }
    serialized = json.dumps(
        material, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _point_id(tenant_id, document_id, chunk_id):
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"{tenant_id}:{document_id}:{chunk_id}",
        )
    )


def _context(document):
    return {
        "document_id": document.id,
        "claim_id": document.claim_id,
        "tenant_id": str(document.claim.tenant_id),
    }


def _claim_ingestion(document, force):
    """
    Atomically move an ingestion row to PROCESSING.

    Returns ``(ingestion, outcome, previous)`` where outcome is ``claimed`` or
    ``skipped``. The conditional UPDATE makes duplicate task delivery safe.
    """
    tenant = document.claim.tenant
    ingestion, _ = DocumentIngestion.objects.get_or_create(
        document=document, defaults={"tenant": tenant}
    )
    if ingestion.tenant_id != tenant.id:
        # Never allow a mismatched tenant mapping to redirect vectors.
        raise PermanentIngestionError(
            "Ingestion tenant does not match the document tenant."
        )

    previous = {
        "status": ingestion.status,
        "content_checksum": ingestion.content_checksum,
        "chunk_count": ingestion.chunk_count,
    }

    allowed = [
        DocumentIngestion.Status.PENDING,
        DocumentIngestion.Status.FAILED,
    ]
    if force:
        allowed.append(DocumentIngestion.Status.COMPLETED)

    now = timezone.now()
    updated = DocumentIngestion.objects.filter(
        pk=ingestion.pk, status__in=allowed
    ).update(
        status=DocumentIngestion.Status.PROCESSING,
        started_at=now,
        completed_at=None,
        error_message="",
        updated_at=now,
    )
    ingestion.refresh_from_db()

    if not updated:
        return ingestion, "skipped", previous

    return ingestion, "claimed", previous


def _mark_completed(ingestion, *, chunks, pages, checksum, metadata, provider, dimension, collection):
    now = timezone.now()
    with transaction.atomic():
        DocumentChunk.objects.filter(document_id=ingestion.document_id).delete()
        DocumentChunk.objects.bulk_create(
            [
                DocumentChunk(
                    document_id=ingestion.document_id,
                    chunk_id=chunk.chunk_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    char_count=chunk.char_count,
                    content_hash=chunk.content_hash,
                    metadata={
                        "tenant_id": str(ingestion.tenant_id),
                        "claim_id": ingestion.document.claim_id,
                        "document_id": ingestion.document_id,
                        "chunk_id": chunk.chunk_id,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "document_type": metadata.get("document_type", ""),
                        "embedding_model": provider.model_name,
                        "content_hash": chunk.content_hash,
                        "char_count": chunk.char_count,
                    },
                    embedding_model=provider.model_name,
                )
                for chunk in chunks
            ],
            batch_size=500,
        )

        DocumentIngestion.objects.filter(pk=ingestion.pk).update(
            status=DocumentIngestion.Status.COMPLETED,
            chunk_count=len(chunks),
            page_count=len(pages),
            embedding_model=provider.model_name,
            embedding_model_version=provider.model_version,
            embedding_dimension=dimension,
            collection_name=collection,
            content_checksum=checksum,
            metadata=metadata,
            error_message="",
            completed_at=now,
            updated_at=now,
        )
        IngestionDispatch.objects.filter(document_id=ingestion.document_id).update(
            status=IngestionDispatch.Status.DISPATCHED,
            last_error="",
            dispatched_at=now,
        )


def _handle_retryable(ingestion, message):
    """
    Record a transient failure.

    Returns ``"retry"`` while attempts remain or ``"failed"`` once the retry
    budget is exhausted. The retry counter is persisted so outbox sweeps and
    stale-task recovery share the same budget.
    """
    sanitized = sanitize_error_message(message) or UNEXPECTED_INGESTION_MESSAGE
    max_retries = getattr(settings, "RAG_INGESTION_MAX_RETRIES", 3)
    now = timezone.now()

    try:
        with transaction.atomic():
            DocumentIngestion.objects.filter(pk=ingestion.pk).update(
                retry_count=F("retry_count") + 1,
                updated_at=now,
            )
            ingestion.refresh_from_db(fields=["retry_count"])

            if ingestion.retry_count > max_retries:
                DocumentIngestion.objects.filter(pk=ingestion.pk).update(
                    status=DocumentIngestion.Status.FAILED,
                    completed_at=now,
                    error_message=sanitized,
                    updated_at=now,
                )
                IngestionDispatch.objects.filter(
                    document_id=ingestion.document_id
                ).update(
                    status=IngestionDispatch.Status.DISPATCHED,
                    last_error=sanitized,
                )
                return "failed"

            DocumentIngestion.objects.filter(pk=ingestion.pk).update(
                status=DocumentIngestion.Status.PENDING,
                error_message=sanitized,
                updated_at=now,
            )
            IngestionDispatch.objects.update_or_create(
                document_id=ingestion.document_id,
                defaults={
                    "status": IngestionDispatch.Status.PENDING,
                    "last_error": sanitized,
                },
            )
            return "retry"
    except DatabaseError:  # pragma: no cover - DB itself unavailable
        logger.exception(
            "rag_ingestion_retry_persist_failed document_id=%s",
            ingestion.document_id,
        )
        return "retry"


def mark_ingestion_failed(document_id, message):
    """Persist a terminal ingestion failure with a sanitized message."""
    sanitized = (
        sanitize_error_message(message) or "Document ingestion failed."
    )
    now = timezone.now()
    with transaction.atomic():
        updated = (
            DocumentIngestion.objects.filter(document_id=document_id)
            .exclude(status=DocumentIngestion.Status.COMPLETED)
            .update(
                status=DocumentIngestion.Status.FAILED,
                completed_at=now,
                error_message=sanitized,
                updated_at=now,
            )
        )
        IngestionDispatch.objects.filter(document_id=document_id).update(
            status=IngestionDispatch.Status.DISPATCHED,
            last_error=sanitized,
        )
    logger.warning(
        "rag_ingestion_marked_failed document_id=%s updated=%s error=%s",
        document_id,
        updated,
        sanitized,
    )
    return updated


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------


def ingest_document(document_id, force=False):
    """
    Ingest one successfully processed claim document.

    Returns a result dict. Permanent failures raise ``PermanentIngestionError``;
    transient failures raise ``RetryableIngestionError`` after persisting a
    retry attempt or, once exhausted, a terminal failure.
    """
    document = (
        ClaimDocument.objects.select_related("claim", "claim__tenant")
        .filter(pk=document_id)
        .first()
    )
    if document is None:
        logger.warning("rag_ingestion_document_missing document_id=%s", document_id)
        return {"document_id": document_id, "status": "MISSING"}

    if document.status != ClaimDocument.Status.COMPLETED:
        logger.info(
            "rag_ingestion_skipped_not_processed document_id=%s status=%s",
            document_id,
            document.status,
        )
        return {
            "document_id": document_id,
            "status": "SKIPPED",
            "reason": "document_not_completed",
        }

    ingestion, outcome, previous = _claim_ingestion(document, force)
    if outcome == "skipped":
        logger.info(
            "rag_ingestion_skipped document_id=%s status=%s",
            document_id,
            ingestion.status,
        )
        return {
            "document_id": document_id,
            "status": "SKIPPED",
            "current_status": ingestion.status,
            "chunks": ingestion.chunk_count,
        }

    context = _context(document)
    tenant = document.claim.tenant
    started = time.monotonic()

    try:
        provider = get_embedding_provider()
        dimension = provider.dimension

        source = _source_from_document(document)
        loader = get_loader(source.mime_type)
        normalized = loader.load(source)
        pages = normalized.pages
        config = _chunking_config()

        result = build_document_chunks(
            tenant_id=str(tenant.id),
            document_id=document.id,
            claim_id=document.claim_id,
            document_type=normalized.document_type,
            pages=pages,
            config=config,
            embedding_model=provider.model_name,
        )
        chunks = result.chunks
        if not chunks:
            raise PermanentIngestionError(
                "Document contains no indexable text."
            )

        checksum = _checksum(pages, config, provider, dimension)
        vector_store = get_vector_store()

        # Idempotency: a replayed task for unchanged content does not re-embed.
        if (
            not force
            and previous["content_checksum"] == checksum
            and previous["chunk_count"] == len(chunks)
            and vector_store.count(tenant, document_id=document.id) == len(chunks)
        ):
            metadata = {
                "document_type": normalized.document_type,
                "loader": normalized.metadata,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
                "chunk_count": len(chunks),
                "duplicates_removed": result.duplicates_removed,
                "embedding_batch_size": getattr(
                    settings, "RAG_EMBEDDING_BATCH_SIZE", 32
                ),
            }
            _mark_completed(
                ingestion,
                chunks=chunks,
                pages=pages,
                checksum=checksum,
                metadata=metadata,
                provider=provider,
                dimension=dimension,
                collection=vector_store.ensure_collection(tenant, dimension),
            )
            logger.info(
                "rag_ingestion_unchanged document_id=%s chunks=%s",
                document_id,
                len(chunks),
            )
            return {
                "document_id": document_id,
                "status": DocumentIngestion.Status.COMPLETED,
                "chunks": len(chunks),
                "skipped": True,
            }

        batch_size = max(getattr(settings, "RAG_EMBEDDING_BATCH_SIZE", 32), 1)
        vectors = []
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors.extend(
                provider.embed_documents([chunk.text for chunk in batch])
            )
        dimension = BaseEmbeddingProvider.validate_vectors(
            vectors, expected_dimension=dimension
        )

        collection = vector_store.ensure_collection(tenant, dimension)
        created_at = timezone.now().isoformat()

        points = []
        for chunk, vector in zip(chunks, vectors):
            points.append(
                VectorPoint(
                    id=_point_id(tenant.id, document.id, chunk.chunk_id),
                    vector=vector,
                    payload={
                        "tenant_id": str(tenant.id),
                        "claim_id": document.claim_id,
                        "document_id": document.id,
                        "chunk_id": chunk.chunk_id,
                        "chunk_index": chunk.chunk_index,
                        "page_number": chunk.page_number,
                        "document_type": normalized.document_type,
                        "embedding_model": provider.model_name,
                        "created_at": created_at,
                        "char_count": chunk.char_count,
                        "content_hash": chunk.content_hash,
                        "text": chunk.text,
                    },
                )
            )

        existing_ids = vector_store.list_document_point_ids(tenant, document.id)
        vector_store.upsert(tenant, points)

        stale_ids = set(existing_ids) - {point.id for point in points}
        if stale_ids:
            vector_store.delete_points(tenant, stale_ids)

        metadata = {
            "document_type": normalized.document_type,
            "loader": normalized.metadata,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "chunk_count": len(chunks),
            "duplicates_removed": result.duplicates_removed,
            "embedding_batch_size": batch_size,
            "stale_vectors_removed": len(stale_ids),
        }

        _mark_completed(
            ingestion,
            chunks=chunks,
            pages=pages,
            checksum=checksum,
            metadata=metadata,
            provider=provider,
            dimension=dimension,
            collection=collection,
        )

    except PermanentIngestionError as exc:
        # Persist the terminal state directly so a direct (non-task) caller and
        # the Celery task both leave the row consistent.
        mark_ingestion_failed(document_id, str(exc))
        logger.warning(
            "rag_ingestion_permanent_failure document_id=%s claim_id=%s "
            "tenant_id=%s error=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            sanitize_error_message(str(exc)),
        )
        raise
    except (EmbeddingError, VectorStoreError) as exc:
        outcome = _handle_retryable(ingestion, str(exc))
        logger.warning(
            "rag_ingestion_transient_failure document_id=%s claim_id=%s "
            "tenant_id=%s outcome=%s retry=%s error=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            outcome,
            ingestion.retry_count,
            sanitize_error_message(str(exc)),
        )
        if outcome == "failed":
            raise PermanentIngestionError(RETRIES_EXHAUSTED_MESSAGE) from exc
        raise RetryableIngestionError(sanitize_error_message(str(exc))) from exc
    except DatabaseError as exc:
        outcome = _handle_retryable(ingestion, UNEXPECTED_INGESTION_MESSAGE)
        logger.exception(
            "rag_ingestion_database_failure document_id=%s claim_id=%s "
            "tenant_id=%s outcome=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            outcome,
        )
        raise RetryableIngestionError(UNEXPECTED_INGESTION_MESSAGE) from exc
    except Exception as exc:
        outcome = _handle_retryable(ingestion, UNEXPECTED_INGESTION_MESSAGE)
        logger.exception(
            "rag_ingestion_unexpected_failure document_id=%s claim_id=%s "
            "tenant_id=%s outcome=%s",
            context["document_id"],
            context["claim_id"],
            context["tenant_id"],
            outcome,
        )
        raise RetryableIngestionError(UNEXPECTED_INGESTION_MESSAGE) from exc

    duration_ms = (time.monotonic() - started) * 1000
    logger.info(
        "rag_ingestion_completed document_id=%s claim_id=%s tenant_id=%s "
        "pages=%s chunks=%s duration_ms=%.2f retry=%s model=%s",
        context["document_id"],
        context["claim_id"],
        context["tenant_id"],
        len(pages),
        len(chunks),
        duration_ms,
        ingestion.retry_count,
        provider.model_name,
    )

    return {
        "document_id": document_id,
        "status": DocumentIngestion.Status.COMPLETED,
        "pages": len(pages),
        "chunks": len(chunks),
    }


def purge_document_ingestion(document_id):
    """
    Remove a document's vectors and chunks while keeping its ingestion row.

    The row stays ``PENDING`` with the dispatch marked ``DISPATCHED`` so the
    reconciler does not immediately re-index it. An explicit re-index resets it.
    """
    document = (
        ClaimDocument.objects.select_related("claim", "claim__tenant")
        .filter(pk=document_id)
        .first()
    )
    if document is None:
        return {"document_id": document_id, "status": "MISSING"}

    tenant = document.claim.tenant
    vector_store = get_vector_store()
    if vector_store.collection_exists(tenant):
        vector_store.delete_document(tenant, document.id)

    now = timezone.now()
    with transaction.atomic():
        DocumentChunk.objects.filter(document_id=document.id).delete()
        DocumentIngestion.objects.filter(document_id=document.id).update(
            status=DocumentIngestion.Status.PENDING,
            chunk_count=0,
            page_count=0,
            content_checksum="",
            metadata={},
            error_message="",
            started_at=None,
            completed_at=None,
            updated_at=now,
        )
        IngestionDispatch.objects.update_or_create(
            document_id=document.id,
            defaults={
                "status": IngestionDispatch.Status.DISPATCHED,
                "last_error": "Purged",
                "dispatched_at": now,
            },
        )

    logger.info(
        "rag_ingestion_purged document_id=%s claim_id=%s tenant_id=%s",
        document.id,
        document.claim_id,
        tenant.id,
    )
    return {"document_id": document.id, "status": "PURGED"}


def semantic_search(
    tenant,
    query,
    *,
    limit=10,
    claim_id=None,
    document_id=None,
    page_number=None,
    score_threshold=None,
):
    """
    Tenant-scoped semantic search interface for Phase 8.

    ``tenant`` must be a resolved tenant instance; a query string never carries
    a tenant ID.
    """
    if tenant is None:
        raise VectorStoreError("Tenant context is required.")
    if not (query or "").strip():
        return []

    provider = get_embedding_provider()
    vector = provider.embed_query(query)
    vector_store = get_vector_store()
    return vector_store.search(
        tenant,
        vector,
        limit=limit,
        claim_id=claim_id,
        document_id=document_id,
        page_number=page_number,
        score_threshold=score_threshold,
    )
