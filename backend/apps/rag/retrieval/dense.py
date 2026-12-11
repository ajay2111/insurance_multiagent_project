"""Dense semantic retrieval through the Phase 7 vector store."""

import logging

from apps.rag.embeddings import get_embedding_provider
from apps.rag.errors import RetrievalError
from apps.rag.models import DocumentChunk
from apps.rag.vectorstore import get_vector_store
from apps.rag.vectorstore.base import tenant_key

from .types import RetrievedChunk

logger = logging.getLogger("apps.rag.retrieval.dense")


class DenseRetriever:
    """Vector similarity search restricted to one tenant collection."""

    def search(
        self,
        tenant,
        query,
        *,
        limit=30,
        claim_id=None,
        document_id=None,
        page_number=None,
        score_threshold=None,
    ):
        key = tenant_key(tenant)
        if not (query or "").strip():
            return []

        try:
            provider = get_embedding_provider()
            vector = provider.embed_query(query)
            hits = get_vector_store().search(
                tenant,
                vector,
                limit=max(int(limit), 1),
                claim_id=claim_id,
                document_id=document_id,
                page_number=page_number,
                score_threshold=score_threshold,
            )
        except Exception as exc:
            logger.exception("rag_dense_search_failed tenant_id=%s", key)
            raise RetrievalError("Dense retrieval failed.") from exc

        results = []
        for hit in hits:
            payload = dict(hit.payload or {})
            # Defence in depth: the collection is tenant-scoped, but a forged
            # payload must never leave the boundary either.
            if str(payload.get("tenant_id")) != key:
                logger.error(
                    "rag_dense_tenant_mismatch tenant_id=%s point_id=%s",
                    key,
                    hit.id,
                )
                continue
            hit_claim = payload.get("claim_id")
            if claim_id is not None and str(hit_claim) != str(claim_id):
                continue
            if document_id is not None and str(
                payload.get("document_id")
            ) != str(document_id):
                continue
            if page_number is not None and str(
                payload.get("page_number")
            ) != str(page_number):
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    chunk_index=int(payload.get("chunk_index", 0) or 0),
                    page_number=int(payload.get("page_number", 0) or 0),
                    document_id=int(payload.get("document_id", 0) or 0),
                    claim_id=int(hit_claim or 0),
                    text=str(payload.get("text", "")),
                    content_hash=str(payload.get("content_hash", "")),
                    document_type=str(payload.get("document_type", "")),
                    embedding_model=str(payload.get("embedding_model", "")),
                    dense_score=float(hit.score),
                    source="dense",
                )
            )

        self._hydrate_text(tenant, results)

        for rank, chunk in enumerate(results, start=1):
            chunk.rank = rank

        logger.debug(
            "rag_dense_search tenant_id=%s matches=%s", key, len(results)
        )
        return results

    @staticmethod
    def _hydrate_text(tenant, results):
        """
        Fill text/document names for payloads written by older index versions.

        Everything is filtered by the tenant's claims; a payload can never pull
        text from another tenant's document.
        """
        missing = [
            chunk
            for chunk in results
            if not chunk.text or not chunk.document_name
        ]
        if not missing:
            return

        document_ids = {chunk.document_id for chunk in missing}
        rows = DocumentChunk.objects.filter(
            document__claim__tenant_id=tenant_key(tenant),
            document_id__in=document_ids,
        ).values(
            "chunk_id",
            "document_id",
            "text",
            "content_hash",
            "metadata",
            "document__original_name",
            "document__ingestion__embedding_model",
        )

        lookup = {
            (row["document_id"], row["chunk_id"]): row for row in rows
        }
        for chunk in missing:
            row = lookup.get((chunk.document_id, chunk.chunk_id))
            if row is None:
                continue
            chunk.text = chunk.text or row["text"]
            chunk.content_hash = chunk.content_hash or (row["content_hash"] or "")
            chunk.document_name = (
                chunk.document_name or row["document__original_name"] or ""
            )
            chunk.document_type = chunk.document_type or (
                (row["metadata"] or {}).get("document_type", "")
            )
            chunk.embedding_model = chunk.embedding_model or (
                row["document__ingestion__embedding_model"] or ""
            )
