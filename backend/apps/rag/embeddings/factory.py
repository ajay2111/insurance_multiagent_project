"""Embedding provider factory driven by Django settings."""

from django.conf import settings

from apps.rag.errors import PermanentIngestionError

from .base import BaseEmbeddingProvider, EmbeddingModelInfo
from .hashing import HashingEmbeddingProvider
from .sentence_transformer import SentenceTransformerEmbeddingProvider

_provider: BaseEmbeddingProvider | None = None
_provider_key = None


def _build_provider():
    provider = (getattr(settings, "RAG_EMBEDDING_PROVIDER", "hashing") or "").lower()

    if provider in {"hashing", "local", "deterministic"}:
        return HashingEmbeddingProvider(
            dimension=getattr(settings, "RAG_HASHING_DIMENSION", 256)
        )

    if provider in {"sentence_transformers", "sentence-transformers", "hf"}:
        return SentenceTransformerEmbeddingProvider(
            model_name=getattr(
                settings,
                "RAG_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            configured_dimension=getattr(settings, "RAG_EMBEDDING_DIMENSION", 0),
            batch_size=getattr(settings, "RAG_EMBEDDING_BATCH_SIZE", 32),
            max_retries=getattr(settings, "RAG_EMBEDDING_MAX_RETRIES", 3),
            retry_backoff=getattr(settings, "RAG_EMBEDDING_RETRY_BACKOFF", 2),
            device=getattr(settings, "RAG_EMBEDDING_DEVICE", None),
        )

    raise PermanentIngestionError("Unknown embedding provider configuration.")


def get_embedding_provider():
    """Return a cached provider for the current settings."""
    global _provider, _provider_key

    key = (
        getattr(settings, "RAG_EMBEDDING_PROVIDER", "hashing"),
        getattr(settings, "RAG_EMBEDDING_MODEL", ""),
        getattr(settings, "RAG_EMBEDDING_DIMENSION", 0),
        getattr(settings, "RAG_HASHING_DIMENSION", 256),
        getattr(settings, "RAG_EMBEDDING_BATCH_SIZE", 32),
        getattr(settings, "RAG_EMBEDDING_MAX_RETRIES", 3),
        getattr(settings, "RAG_EMBEDDING_RETRY_BACKOFF", 2),
        getattr(settings, "RAG_EMBEDDING_DEVICE", None),
    )
    if _provider is None or _provider_key != key:
        _provider = _build_provider()
        _provider_key = key
    return _provider


def reset_embedding_provider():
    """Drop the cached provider (used by tests and after settings changes)."""
    global _provider, _provider_key
    _provider = None
    _provider_key = None


__all__ = [
    "BaseEmbeddingProvider",
    "EmbeddingModelInfo",
    "get_embedding_provider",
    "reset_embedding_provider",
]
