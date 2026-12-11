"""Advanced tenant-scoped retrieval (Phase 8)."""

from .context import ContextBuilder
from .dense import DenseRetriever
from .engine import RetrievalEngine, retrieve
from .evaluation import (
    EvaluationCase,
    EvaluationOutcome,
    evaluate_retrieval,
    load_dataset,
)
from .fusion import reciprocal_rank_fusion
from .metrics import (
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    retrieval_metrics,
)
from .query import build_query_plan, expand_query, normalize_query
from .rerank import (
    BaseReranker,
    CrossEncoderReranker,
    LexicalReranker,
    NoOpReranker,
    get_reranker,
    reset_reranker,
)
from .sparse import BM25Scorer, SparseRetriever, tokenize
from .types import (
    ContextResult,
    QueryPlan,
    RetrievalConfig,
    RetrievalResult,
    RetrievedChunk,
)

__all__ = [
    "BM25Scorer",
    "BaseReranker",
    "ContextBuilder",
    "ContextResult",
    "CrossEncoderReranker",
    "DenseRetriever",
    "EvaluationCase",
    "EvaluationOutcome",
    "LexicalReranker",
    "NoOpReranker",
    "QueryPlan",
    "RetrievalConfig",
    "RetrievalEngine",
    "RetrievalResult",
    "RetrievedChunk",
    "SparseRetriever",
    "build_query_plan",
    "evaluate_retrieval",
    "expand_query",
    "get_reranker",
    "load_dataset",
    "ndcg_at_k",
    "normalize_query",
    "percentile",
    "precision_at_k",
    "reciprocal_rank",
    "reciprocal_rank_fusion",
    "recall_at_k",
    "reset_reranker",
    "retrieval_metrics",
    "retrieve",
    "tokenize",
]
