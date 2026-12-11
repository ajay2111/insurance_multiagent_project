"""Typed retrieval primitives shared by every Phase 8 component."""

from dataclasses import asdict, dataclass, field

from django.conf import settings

from apps.rag.errors import RetrievalError

STRATEGIES = ("dense", "sparse", "hybrid")


@dataclass(frozen=True)
class RetrievalConfig:
    """Validated, immutable retrieval configuration."""

    strategy: str = "hybrid"
    top_k: int = 10
    candidate_k: int = 30
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    rrf_k: int = 60
    min_score: float = 0.0
    max_context_tokens: int = 1500
    max_context_chars: int = 6000
    chars_per_token: float = 4.0
    snippet_chars: int = 500
    rerank_provider: str = "none"
    rerank_model: str = ""
    rerank_top_n: int = 10
    query_expansion: bool = True
    max_query_variants: int = 3
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    max_bm25_chunks: int = 5000

    def __post_init__(self):
        if self.strategy not in STRATEGIES:
            raise RetrievalError("Unknown retrieval strategy.")
        if self.top_k < 1:
            raise RetrievalError("top_k must be at least 1.")
        if self.candidate_k < self.top_k:
            raise RetrievalError("candidate_k must be at least top_k.")
        if self.dense_weight < 0 or self.sparse_weight < 0:
            raise RetrievalError("Retriever weights cannot be negative.")
        if self.dense_weight + self.sparse_weight <= 0:
            raise RetrievalError("At least one retriever weight must be positive.")
        if self.rrf_k < 1:
            raise RetrievalError("RRF k must be at least 1.")
        if not 0.0 <= self.min_score <= 1.0:
            raise RetrievalError("min_score must be within [0, 1].")
        if self.max_context_tokens < 1 or self.max_context_chars < 1:
            raise RetrievalError("Context limits must be positive.")
        if self.chars_per_token <= 0:
            raise RetrievalError("chars_per_token must be positive.")
        if self.rerank_provider not in {"none", "lexical", "cross_encoder"}:
            raise RetrievalError("Unknown rerank provider.")
        if self.rerank_top_n < 1:
            raise RetrievalError("rerank_top_n must be at least 1.")
        if self.max_query_variants < 1:
            raise RetrievalError("max_query_variants must be at least 1.")

    @classmethod
    def from_settings(cls, **overrides):
        """Build from Django settings; explicit overrides win."""

        values = {
            "strategy": getattr(settings, "RAG_RETRIEVAL_STRATEGY", "hybrid"),
            "top_k": getattr(settings, "RAG_RETRIEVAL_TOP_K", 10),
            "candidate_k": getattr(settings, "RAG_RETRIEVAL_CANDIDATE_K", 30),
            "dense_weight": float(
                getattr(settings, "RAG_RETRIEVAL_DENSE_WEIGHT", 0.7)
            ),
            "sparse_weight": float(
                getattr(settings, "RAG_RETRIEVAL_SPARSE_WEIGHT", 0.3)
            ),
            "rrf_k": getattr(settings, "RAG_RETRIEVAL_RRF_K", 60),
            "min_score": float(getattr(settings, "RAG_RETRIEVAL_MIN_SCORE", 0.0)),
            "max_context_tokens": getattr(
                settings, "RAG_CONTEXT_MAX_TOKENS", 1500
            ),
            "max_context_chars": getattr(settings, "RAG_CONTEXT_MAX_CHARS", 6000),
            "chars_per_token": float(
                getattr(settings, "RAG_CONTEXT_CHARS_PER_TOKEN", 4.0)
            ),
            "snippet_chars": getattr(
                settings, "RAG_RETRIEVAL_SNIPPET_CHARS", 500
            ),
            "rerank_provider": getattr(
                settings, "RAG_RERANK_PROVIDER", "none"
            ),
            "rerank_model": getattr(settings, "RAG_RERANK_MODEL", ""),
            "rerank_top_n": getattr(settings, "RAG_RERANK_TOP_N", 10),
            "query_expansion": bool(
                getattr(settings, "RAG_QUERY_EXPANSION", True)
            ),
            "max_query_variants": getattr(
                settings, "RAG_QUERY_MAX_VARIANTS", 3
            ),
            "bm25_k1": float(getattr(settings, "RAG_BM25_K1", 1.5)),
            "bm25_b": float(getattr(settings, "RAG_BM25_B", 0.75)),
            "max_bm25_chunks": getattr(settings, "RAG_BM25_MAX_CHUNKS", 5000),
        }
        values.update(overrides)
        return cls(**values)

    def as_dict(self):
        return asdict(self)


@dataclass
class RetrievedChunk:
    """One retrieved chunk with provenance and per-stage scores."""

    chunk_id: str
    document_id: int
    claim_id: int
    page_number: int
    text: str
    chunk_index: int = 0
    document_type: str = ""
    embedding_model: str = ""
    content_hash: str = ""
    document_name: str = ""
    dense_score: float | None = None
    sparse_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    source: str = ""
    rank: int = 0

    @property
    def key(self):
        return (self.document_id, self.chunk_id)

    def relevance_score(self):
        """
        Score used for relevance gating and ordering after reranking.

        Priority: cross-encoder/lexical rerank score, then dense cosine
        similarity, then the fused RRF score, then a bounded BM25 score. The
        threshold therefore always operates on a comparable [0, 1] value.
        """
        if self.rerank_score is not None:
            return float(self.rerank_score)
        if self.dense_score is not None:
            return float(self.dense_score)
        if self.fused_score is not None:
            return float(self.fused_score)
        if self.sparse_score is not None:
            # BM25 is unbounded; squash monotonically into [0, 1).
            return self.sparse_score / (1.0 + self.sparse_score)
        return 0.0

    def snippet(self, limit=500):
        text = " ".join((self.text or "").split())
        if limit > 0 and len(text) > limit:
            return text[: max(limit - 1, 0)].rstrip() + "\u2026"
        return text

    def citation(self, citation_id, snippet_chars=500):
        return {
            "citation_id": citation_id,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "claim_id": self.claim_id,
            "page_number": self.page_number,
            "document_type": self.document_type,
            "score": round(self.relevance_score(), 6),
            "snippet": self.snippet(snippet_chars),
        }

    def to_dict(self, snippet_chars=500):
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "claim_id": self.claim_id,
            "page_number": self.page_number,
            "document_type": self.document_type,
            "chunk_index": self.chunk_index,
            "score": round(self.relevance_score(), 6),
            "dense_score": (
                round(self.dense_score, 6)
                if self.dense_score is not None
                else None
            ),
            "sparse_score": (
                round(self.sparse_score, 6)
                if self.sparse_score is not None
                else None
            ),
            "rerank_score": (
                round(self.rerank_score, 6)
                if self.rerank_score is not None
                else None
            ),
            "snippet": self.snippet(snippet_chars),
            "source": self.source,
        }


@dataclass
class QueryPlan:
    original: str
    normalized: str
    variants: list = field(default_factory=list)

    def all_queries(self):
        seen = []
        for value in [self.normalized, *self.variants]:
            if value and value not in seen:
                seen.append(value)
        return seen


@dataclass
class ContextResult:
    context: str
    citations: list
    chunks: list
    dropped: int
    estimated_tokens: int


@dataclass
class RetrievalResult:
    query: str
    normalized_query: str
    query_variants: list
    strategy: str
    tenant_id: str
    claim_id: int | None
    matches: list
    citations: list
    context: str
    no_answer: bool = False
    no_answer_reason: str | None = None
    degraded: bool = False
    warnings: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    estimated_context_tokens: int = 0

    def as_dict(self, snippet_chars=500):
        return {
            "query": self.query,
            "normalized_query": self.normalized_query,
            "query_variants": list(self.query_variants),
            "strategy": self.strategy,
            "tenant_id": self.tenant_id,
            "claim_id": self.claim_id,
            "no_answer": self.no_answer,
            "no_answer_reason": self.no_answer_reason,
            "degraded": self.degraded,
            "warnings": list(self.warnings),
            "context": self.context,
            "citations": list(self.citations),
            "matches": [
                match.to_dict(snippet_chars=snippet_chars)
                for match in self.matches
            ],
            "timings_ms": dict(self.timings_ms),
            "counts": dict(self.counts),
            "estimated_context_tokens": self.estimated_context_tokens,
        }
