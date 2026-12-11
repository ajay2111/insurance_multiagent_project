"""Phase 8 retrieval engine: dense + sparse + RRF + rerank + context."""

import logging
import time
from dataclasses import replace

from django.conf import settings

from apps.rag.errors import (
    InvalidQueryError,
    RetrievalError,
    RetrievalUnavailableError,
)
from apps.rag.vectorstore.base import tenant_key

from .context import ContextBuilder
from .dense import DenseRetriever
from .fusion import reciprocal_rank_fusion
from .query import build_query_plan
from .rerank import get_reranker
from .sparse import SparseRetriever
from .types import RetrievalConfig, RetrievalResult

logger = logging.getLogger("apps.rag.retrieval")

DENSE_FAILED_WARNING = "Dense retrieval failed; keyword results only."
SPARSE_FAILED_WARNING = "Keyword retrieval failed; semantic results only."
RERANK_FAILED_WARNING = "Reranking failed; fused ranking retained."
RETRIEVAL_FAILED_MESSAGE = "Retrieval is temporarily unavailable."


def _positive_int(value, name):
    if value is None:
        return None
    if isinstance(value, bool):
        raise InvalidQueryError(f"{name} must be a positive integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidQueryError(f"{name} must be a positive integer.") from exc
    if parsed < 1:
        raise InvalidQueryError(f"{name} must be a positive integer.")
    return parsed


class RetrievalEngine:
    """
    Execute one tenant-scoped retrieval request.

    The tenant is a required, resolved object (never a client argument). Every
    stage is scoped to that tenant and the final result is filtered again as
    defence in depth.
    """

    def __init__(self, config=None):
        self.config = config or RetrievalConfig.from_settings()
        self.dense = DenseRetriever()
        self.sparse = SparseRetriever()
        self.context = ContextBuilder(self.config)

    def search(
        self,
        tenant,
        query,
        *,
        claim_id=None,
        document_id=None,
        page_number=None,
        top_k=None,
        strategy=None,
        min_score=None,
        rerank_provider=None,
    ):
        started = time.perf_counter()
        key = tenant_key(tenant)
        claim_id = _positive_int(claim_id, "claim_id")
        document_id = _positive_int(document_id, "document_id")
        page_number = _positive_int(page_number, "page_number")

        config = self._config_for(
            top_k=top_k,
            strategy=strategy,
            min_score=min_score,
            rerank_provider=rerank_provider,
        )

        max_length = int(getattr(settings, "RAG_QUERY_MAX_LENGTH", 1000))
        plan = build_query_plan(
            query,
            max_length=max_length,
            expansion=config.query_expansion,
            max_variants=config.max_query_variants,
        )

        timings = {}
        counts = {
            "dense_candidates": 0,
            "sparse_candidates": 0,
            "fused_candidates": 0,
            "ranked_candidates": 0,
            "after_threshold": 0,
            "returned": 0,
            "context_chunks": 0,
        }
        warnings = []

        if not plan.normalized:
            timings["total_ms"] = self._elapsed_ms(started)
            return RetrievalResult(
                query=str(query or ""),
                normalized_query="",
                query_variants=[],
                strategy=config.strategy,
                tenant_id=key,
                claim_id=claim_id,
                matches=[],
                citations=[],
                context="",
                no_answer=True,
                no_answer_reason="empty_query",
                timings_ms=timings,
                counts=counts,
            )

        dense_hits = []
        sparse_hits = []
        dense_failed = False
        sparse_failed = False

        if config.strategy in {"dense", "hybrid"}:
            try:
                dense_hits, timings["dense_ms"] = self._timed(
                    lambda: self.dense.search(
                        tenant,
                        plan.normalized,
                        limit=config.candidate_k,
                        claim_id=claim_id,
                        document_id=document_id,
                        page_number=page_number,
                    )
                )
            except RetrievalError:
                if config.strategy == "dense":
                    raise
                dense_failed = True
                warnings.append(DENSE_FAILED_WARNING)
                logger.warning(
                    "rag_retrieval_dense_degraded tenant_id=%s claim_id=%s",
                    key,
                    claim_id,
                )

        if config.strategy in {"sparse", "hybrid"}:
            try:
                sparse_hits, timings["sparse_ms"] = self._timed(
                    lambda: self.sparse.search(
                        tenant,
                        plan,
                        limit=config.candidate_k,
                        claim_id=claim_id,
                        document_id=document_id,
                        page_number=page_number,
                        k1=config.bm25_k1,
                        b=config.bm25_b,
                        max_chunks=config.max_bm25_chunks,
                    )
                )
            except RetrievalError:
                if config.strategy == "sparse":
                    raise
                sparse_failed = True
                warnings.append(SPARSE_FAILED_WARNING)
                logger.warning(
                    "rag_retrieval_sparse_degraded tenant_id=%s claim_id=%s",
                    key,
                    claim_id,
                )

        if config.strategy == "hybrid" and dense_failed and sparse_failed:
            logger.error(
                "rag_retrieval_all_retrievers_failed tenant_id=%s claim_id=%s",
                key,
                claim_id,
            )
            raise RetrievalUnavailableError(RETRIEVAL_FAILED_MESSAGE)

        if config.strategy == "dense":
            ranked = list(dense_hits)
        elif config.strategy == "sparse":
            ranked = list(sparse_hits)
        elif dense_failed:
            ranked = list(sparse_hits)
        elif sparse_failed:
            ranked = list(dense_hits)
        else:
            ranked = reciprocal_rank_fusion(
                dense_hits,
                sparse_hits,
                k=config.rrf_k,
                dense_weight=config.dense_weight,
                sparse_weight=config.sparse_weight,
            )

        counts["dense_candidates"] = len(dense_hits)
        counts["sparse_candidates"] = len(sparse_hits)
        counts["fused_candidates"] = len(ranked)
        timings["fusion_ms"] = self._elapsed_ms(started)

        if config.rerank_provider != "none" and ranked:
            rerank_started = time.perf_counter()
            try:
                reranker = get_reranker(
                    config.rerank_provider, config.rerank_model
                )
                ranked = reranker.rerank(
                    plan.normalized,
                    ranked[: config.candidate_k],
                    top_n=max(config.rerank_top_n, config.top_k),
                )
            except RetrievalError:
                warnings.append(RERANK_FAILED_WARNING)
                logger.warning(
                    "rag_retrieval_rerank_degraded tenant_id=%s claim_id=%s",
                    key,
                    claim_id,
                )
            except Exception:  # pragma: no cover - defensive
                warnings.append(RERANK_FAILED_WARNING)
                logger.exception(
                    "rag_retrieval_rerank_unexpected tenant_id=%s claim_id=%s",
                    key,
                    claim_id,
                )
            timings["rerank_ms"] = self._elapsed_ms(rerank_started)

        counts["ranked_candidates"] = len(ranked)

        # Relevance gate. ``relevance_score`` is the rerank score when present,
        # otherwise cosine similarity (dense) or a bounded BM25 value.
        filtered = [
            chunk
            for chunk in ranked
            if chunk.relevance_score() >= config.min_score
        ]
        counts["after_threshold"] = len(filtered)
        matches = filtered[: config.top_k]
        counts["returned"] = len(matches)

        if not matches:
            timings["total_ms"] = self._elapsed_ms(started)
            return RetrievalResult(
                query=str(query or ""),
                normalized_query=plan.normalized,
                query_variants=plan.variants,
                strategy=config.strategy,
                tenant_id=key,
                claim_id=claim_id,
                matches=[],
                citations=[],
                context="",
                no_answer=True,
                no_answer_reason=(
                    "insufficient_evidence" if ranked else "no_results"
                ),
                degraded=bool(warnings),
                warnings=warnings,
                timings_ms=timings,
                counts=counts,
            )

        context_started = time.perf_counter()
        built = self.context.build(tenant, matches)
        timings["context_ms"] = self._elapsed_ms(context_started)
        counts["context_chunks"] = len(built.chunks)
        timings["total_ms"] = self._elapsed_ms(started)

        no_answer = not built.chunks
        logger.info(
            "rag_retrieval_completed tenant_id=%s claim_id=%s strategy=%s "
            "dense=%s sparse=%s returned=%s context=%s degraded=%s "
            "duration_ms=%.2f",
            key,
            claim_id,
            config.strategy,
            counts["dense_candidates"],
            counts["sparse_candidates"],
            counts["returned"],
            counts["context_chunks"],
            bool(warnings),
            timings["total_ms"],
        )

        return RetrievalResult(
            query=str(query or ""),
            normalized_query=plan.normalized,
            query_variants=plan.variants,
            strategy=config.strategy,
            tenant_id=key,
            claim_id=claim_id,
            matches=matches,
            citations=built.citations,
            context=built.context,
            no_answer=no_answer,
            no_answer_reason="context_budget_exceeded" if no_answer else None,
            degraded=bool(warnings),
            warnings=warnings,
            timings_ms=timings,
            counts=counts,
            estimated_context_tokens=built.estimated_tokens,
        )

    def _config_for(self, *, top_k, strategy, min_score, rerank_provider):
        overrides = {}
        if top_k is not None:
            overrides["top_k"] = _positive_int(top_k, "top_k")
            overrides.setdefault(
                "candidate_k", max(self.config.candidate_k, overrides["top_k"])
            )
        if strategy is not None:
            overrides["strategy"] = str(strategy).strip().lower()
        if min_score is not None:
            try:
                overrides["min_score"] = float(min_score)
            except (TypeError, ValueError) as exc:
                raise InvalidQueryError("min_score must be a number.") from exc
        if rerank_provider is not None:
            overrides["rerank_provider"] = str(rerank_provider).strip().lower()
        return replace(self.config, **overrides) if overrides else self.config

    @staticmethod
    def _timed(callable_):
        started = time.perf_counter()
        value = callable_()
        return value, RetrievalEngine._elapsed_ms(started)

    @staticmethod
    def _elapsed_ms(started):
        return round((time.perf_counter() - started) * 1000, 2)


def retrieve(tenant, query, **kwargs):
    """Convenience entry point used by the API and later agent phases."""
    return RetrievalEngine().search(tenant, query, **kwargs)
