"""Token-aware context assembly with citations and duplicate removal."""

import hashlib
import logging
import math

from apps.claims.models import ClaimDocument
from apps.rag.vectorstore.base import tenant_key

from .types import ContextResult

logger = logging.getLogger("apps.rag.retrieval.context")

_CONTEXT_OVERHEAD_CHARS = 64
_MIN_TRUNCATED_CHARS = 200


class ContextBuilder:
    """
    Assemble a bounded context window from ranked chunks.

    Only chunks that survive deduplication and the token/character budget are
    cited, so a citation always corresponds to text the caller can see.
    """

    def __init__(self, config):
        self.config = config

    def build(self, tenant, chunks):
        candidates = self._dedupe(chunks)
        self._attach_document_names(tenant, candidates)
        candidates.sort(
            key=lambda chunk: (
                -chunk.relevance_score(),
                chunk.document_id,
                chunk.chunk_index,
                chunk.chunk_id,
            )
        )

        char_budget = min(
            int(self.config.max_context_chars),
            int(self.config.max_context_tokens * self.config.chars_per_token),
        )
        parts = []
        used = []
        citations = []
        total_chars = 0
        dropped = 0

        for chunk in candidates:
            text = " ".join((chunk.text or "").split())
            if not text:
                dropped += 1
                continue

            overhead = _CONTEXT_OVERHEAD_CHARS
            if used and total_chars + len(text) + overhead > char_budget:
                dropped += 1
                continue
            if not used and len(text) + overhead > char_budget:
                # Never return an empty context when at least one result exists.
                keep = max(char_budget - overhead, _MIN_TRUNCATED_CHARS)
                text = text[:keep].rstrip() + "\u2026"

            citation_id = f"S{len(used) + 1}"
            document_label = chunk.document_name or f"document {chunk.document_id}"
            parts.append(
                f"[{citation_id}] {document_label} page {chunk.page_number} "
                f"score {chunk.relevance_score():.3f}\n{text}"
            )
            used.append(chunk)
            citations.append(
                chunk.citation(
                    citation_id, snippet_chars=self.config.snippet_chars
                )
            )
            total_chars += len(parts[-1]) + 1

        estimated_tokens = self._estimate_tokens(parts)
        while (
            len(used) > 1 and estimated_tokens > self.config.max_context_tokens
        ):
            parts.pop()
            used.pop()
            citations.pop()
            dropped += 1
            estimated_tokens = self._estimate_tokens(parts)

        return ContextResult(
            context="\n\n".join(parts),
            citations=citations,
            chunks=used,
            dropped=dropped,
            estimated_tokens=estimated_tokens,
        )

    def _estimate_tokens(self, parts):
        if not parts:
            return 0
        chars = sum(len(part) for part in parts)
        return math.ceil(chars / self.config.chars_per_token) + 8 * len(parts)

    def _dedupe(self, chunks):
        seen = set()
        unique = []
        for chunk in chunks:
            text = " ".join((chunk.text or "").split())
            fingerprint = chunk.content_hash or hashlib.sha256(
                text.lower().encode("utf-8")
            ).hexdigest()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            unique.append(chunk)
        return unique

    @staticmethod
    def _attach_document_names(tenant, chunks):
        missing = {
            chunk.document_id for chunk in chunks if not chunk.document_name
        }
        if not missing:
            return
        rows = ClaimDocument.objects.filter(
            claim__tenant_id=tenant_key(tenant),
            id__in=missing,
        ).values_list("id", "original_name")
        names = {document_id: name for document_id, name in rows}
        for chunk in chunks:
            if not chunk.document_name:
                chunk.document_name = names.get(chunk.document_id, "")
