"""Configurable reranking: lexical fallback and lazy CrossEncoder models."""

import logging
import math
import threading
from abc import ABC, abstractmethod
from dataclasses import replace

from django.conf import settings

from apps.rag.errors import RetrievalError

from .sparse import tokenize

logger = logging.getLogger("apps.rag.retrieval.rerank")

_PROVIDERS = ("none", "lexical", "cross_encoder")


def _pre_rerank_score(chunk):
    """Original retrieval evidence, used only as a deterministic tie-break."""
    for value in (chunk.fused_score, chunk.dense_score, chunk.sparse_score):
        if value is not None:
            return float(value)
    return 0.0


class BaseReranker(ABC):
    provider_name = "none"

    @abstractmethod
    def rerank(self, query, chunks, *, top_n=10):
        """Return a re-scored, re-ordered list of at most ``top_n`` chunks."""


class NoOpReranker(BaseReranker):
    provider_name = "none"

    def rerank(self, query, chunks, *, top_n=10):
        return list(chunks)[: max(int(top_n), 1)]


class LexicalReranker(BaseReranker):
    """
    Deterministic overlap reranker.

    Not a semantic cross-encoder: it rewards query-term coverage and exact
    phrase matches. It exists as a dependency-free default and as a test
    double, and is labelled ``lexical`` in the result metadata.
    """

    provider_name = "lexical"

    def rerank(self, query, chunks, *, top_n=10):
        query_tokens = set(tokenize(query))
        if not query_tokens:
            return list(chunks)[: max(int(top_n), 1)]

        needle = " ".join((query or "").lower().split())
        rescored = []
        for chunk in chunks:
            document_tokens = set(tokenize(chunk.text))
            overlap = len(query_tokens & document_tokens) / len(query_tokens)
            phrase_bonus = (
                0.2 if needle and needle in " ".join(chunk.text.lower().split()) else 0.0
            )
            score = min(1.0, overlap + phrase_bonus)
            rescored.append(replace(chunk, rerank_score=float(score)))

        rescored.sort(
            key=lambda chunk: (
                -chunk.rerank_score,
                -_pre_rerank_score(chunk),
                chunk.document_id,
                chunk.chunk_index,
            )
        )
        ordered = rescored[: max(int(top_n), 1)]
        for rank, chunk in enumerate(ordered, start=1):
            chunk.rank = rank
        return ordered


class CrossEncoderReranker(BaseReranker):
    """Hugging Face CrossEncoder reranker, loaded lazily on first use."""

    provider_name = "cross_encoder"

    def __init__(self, model_name, *, device=None, batch_size=16):
        if not model_name:
            raise RetrievalError("A cross-encoder model name is required.")
        self.model_name = model_name
        self.device = device
        self.batch_size = max(int(batch_size), 1)
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RetrievalError(
                    "sentence-transformers is required for cross-encoder reranking."
                ) from exc
            try:
                kwargs = {}
                if self.device:
                    kwargs["device"] = self.device
                self._model = CrossEncoder(self.model_name, **kwargs)
            except Exception as exc:
                logger.exception(
                    "rag_rerank_model_load_failed model=%s", self.model_name
                )
                raise RetrievalError(
                    "Reranking model could not be loaded."
                ) from exc
            return self._model

    def rerank(self, query, chunks, *, top_n=10):
        chunks = list(chunks)[: max(int(top_n), 1)]
        if not chunks:
            return []

        model = self._get_model()
        pairs = [(query, chunk.text[:4000]) for chunk in chunks]
        try:
            raw_scores = model.predict(
                pairs, batch_size=self.batch_size, show_progress_bar=False
            )
        except Exception as exc:
            logger.exception(
                "rag_rerank_failed model=%s chunks=%s",
                self.model_name,
                len(chunks),
            )
            raise RetrievalError("Reranking failed.") from exc

        rescored = []
        for chunk, raw in zip(chunks, raw_scores):
            score = float(raw)
            # Cross-encoder logits are unbounded; sigmoid keeps the relevance
            # gate and API scores in [0, 1].
            normalized = 1.0 / (1.0 + math.exp(-max(min(score, 60.0), -60.0)))
            rescored.append(replace(chunk, rerank_score=normalized))

        rescored.sort(
            key=lambda chunk: (
                -chunk.rerank_score,
                -_pre_rerank_score(chunk),
                chunk.document_id,
                chunk.chunk_index,
            )
        )
        ordered = rescored[: max(int(top_n), 1)]
        for rank, chunk in enumerate(ordered, start=1):
            chunk.rank = rank
        return ordered


_reranker = None
_reranker_key = None
_lock = threading.Lock()


def get_reranker(provider=None, model=None):
    """Return a cached reranker for the configured provider/model."""
    global _reranker, _reranker_key

    provider = provider or getattr(settings, "RAG_RERANK_PROVIDER", "none")
    model = model or getattr(settings, "RAG_RERANK_MODEL", "")
    if provider not in _PROVIDERS:
        raise RetrievalError("Unknown rerank provider.")

    key = (provider, model)
    with _lock:
        if _reranker is not None and _reranker_key == key:
            return _reranker
        if provider == "lexical":
            _reranker = LexicalReranker()
        elif provider == "cross_encoder":
            _reranker = CrossEncoderReranker(
                model,
                device=getattr(settings, "RAG_RERANK_DEVICE", None),
                batch_size=getattr(settings, "RAG_RERANK_BATCH_SIZE", 16),
            )
        else:
            _reranker = NoOpReranker()
        _reranker_key = key
        return _reranker


def reset_reranker():
    global _reranker, _reranker_key
    with _lock:
        _reranker = None
        _reranker_key = None
