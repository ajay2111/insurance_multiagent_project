"""Vector store factory driven by Django settings."""

from django.conf import settings

from apps.rag.errors import PermanentIngestionError

from .base import BaseVectorStore
from .memory import MemoryVectorStore
from .qdrant import QdrantVectorStore

_store: BaseVectorStore | None = None
_store_key = None


def _build_store():
    backend = (getattr(settings, "RAG_VECTOR_STORE", "qdrant") or "").lower()

    if backend in {"memory", "inmemory", "in-memory"}:
        return MemoryVectorStore()

    if backend == "qdrant":
        return QdrantVectorStore(
            url=getattr(settings, "RAG_QDRANT_URL", "") or "",
            location=getattr(settings, "RAG_QDRANT_LOCATION", ":memory:"),
            api_key=getattr(settings, "RAG_QDRANT_API_KEY", "") or "",
            timeout=getattr(settings, "RAG_QDRANT_TIMEOUT", 10),
        )

    raise PermanentIngestionError("Unknown vector store configuration.")


def get_vector_store():
    """Return the cached vector store for the current settings."""
    global _store, _store_key

    key = (
        getattr(settings, "RAG_VECTOR_STORE", "qdrant"),
        getattr(settings, "RAG_QDRANT_URL", ""),
        getattr(settings, "RAG_QDRANT_LOCATION", ":memory:"),
        getattr(settings, "RAG_QDRANT_API_KEY", ""),
        getattr(settings, "RAG_QDRANT_TIMEOUT", 10),
    )
    if _store is None or _store_key != key:
        _store = _build_store()
        _store_key = key
    return _store


def reset_vector_store():
    """Close and drop the cached store (used by tests and after settings changes)."""
    global _store, _store_key
    if _store is not None:
        _store.close()
    _store = None
    _store_key = None


__all__ = [
    "BaseVectorStore",
    "MemoryVectorStore",
    "QdrantVectorStore",
    "get_vector_store",
    "reset_vector_store",
]
