"""BM25 sparse retrieval over the canonical chunk table (tenant scoped)."""

import logging
import math
import re

from apps.rag.errors import RetrievalError
from apps.rag.models import DocumentChunk
from apps.rag.vectorstore.base import tenant_key

from .types import RetrievedChunk

logger = logging.getLogger("apps.rag.retrieval.sparse")

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had
    has have he her here hers him his how i if in into is it its me more most
    my no not of on or our ours she should so some such than that the their
    them then there these they this those to too up us was we were what when
    where which who why will with would you your yours
    """.split()
)
_EXPANSION_WEIGHT = 0.5


def tokenize(text):
    return [
        token
        for token in _TOKEN.findall((text or "").lower())
        if len(token) >= 2 and token not in _STOPWORDS
    ]


class BM25Scorer:
    """Okapi BM25 with corpus-level document frequencies."""

    def __init__(self, documents, *, k1=1.5, b=0.75):
        if not 0.0 <= b <= 1.0:
            raise RetrievalError("BM25 b must be within [0, 1].")
        if k1 < 0:
            raise RetrievalError("BM25 k1 cannot be negative.")

        self.k1 = float(k1)
        self.b = float(b)
        self.documents = documents
        self.doc_tokens = [tokenize(chunk.text) for chunk in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.average_length = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths
            else 0.0
        )

        frequencies = {}
        for tokens in self.doc_tokens:
            for token in set(tokens):
                frequencies[token] = frequencies.get(token, 0) + 1
        total = len(self.documents)
        self.idf = {
            token: math.log(1 + (total - df + 0.5) / (df + 0.5))
            for token, df in frequencies.items()
        }
        self._frequencies = [self._count(tokens) for tokens in self.doc_tokens]

    @staticmethod
    def _count(tokens):
        counts = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        return counts

    def score(self, query_tokens):
        if not self.documents or not query_tokens:
            return [0.0] * len(self.documents)

        scores = []
        for counts, length in zip(self._frequencies, self.doc_lengths):
            score = 0.0
            for token in query_tokens:
                frequency = counts.get(token, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * (length / (self.average_length or 1.0))
                )
                score += self.idf.get(token, 0.0) * (
                    frequency * (self.k1 + 1) / denominator
                )
            scores.append(score)
        return scores


class SparseRetriever:
    """Keyword retrieval over DocumentChunk rows for one tenant."""

    def search(
        self,
        tenant,
        query_plan,
        *,
        limit=30,
        claim_id=None,
        document_id=None,
        page_number=None,
        k1=1.5,
        b=0.75,
        max_chunks=5000,
    ):
        key = tenant_key(tenant)
        queries = [query for query in query_plan.all_queries() if tokenize(query)]
        if not queries:
            return []

        queryset = DocumentChunk.objects.filter(
            document__claim__tenant_id=key,
            document__status="COMPLETED",
        )
        if claim_id is not None:
            queryset = queryset.filter(document__claim_id=int(claim_id))
        if document_id is not None:
            queryset = queryset.filter(document_id=int(document_id))
        if page_number is not None:
            queryset = queryset.filter(page_number=int(page_number))

        rows = list(
            queryset.order_by("document_id", "chunk_index", "id")
            .values(
                "chunk_id",
                "chunk_index",
                "page_number",
                "text",
                "content_hash",
                "document_id",
                "document__claim_id",
                "document__original_name",
                "document__mime_type",
                "document__ingestion__embedding_model",
                "metadata",
            )[: max(int(max_chunks), 1)]
        )
        if not rows:
            return []

        chunks = [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                chunk_index=row["chunk_index"],
                page_number=row["page_number"],
                document_id=row["document_id"],
                claim_id=row["document__claim_id"],
                text=row["text"],
                content_hash=row["content_hash"] or "",
                document_name=row["document__original_name"] or "",
                document_type=(row["metadata"] or {}).get("document_type", ""),
                embedding_model=row["document__ingestion__embedding_model"] or "",
                source="sparse",
            )
            for row in rows
        ]

        scorer = BM25Scorer(chunks, k1=k1, b=b)
        totals = [0.0] * len(chunks)
        for position, query in enumerate(queries):
            weight = 1.0 if position == 0 else _EXPANSION_WEIGHT
            for index, score in enumerate(scorer.score(tokenize(query))):
                if score > 0:
                    totals[index] += weight * score

        ranked = sorted(
            (
                (score, chunk)
                for score, chunk in zip(totals, chunks)
                if score > 0
            ),
            key=lambda item: (-item[0], item[1].document_id, item[1].chunk_index),
        )[: max(int(limit), 1)]

        results = []
        for rank, (score, chunk) in enumerate(ranked, start=1):
            chunk.sparse_score = float(score)
            chunk.rank = rank
            chunk.source = "sparse"
            results.append(chunk)

        logger.debug(
            "rag_sparse_search tenant_id=%s chunks=%s matches=%s",
            key,
            len(chunks),
            len(results),
        )
        return results
