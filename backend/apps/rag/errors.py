"""Controlled failure types for the RAG ingestion pipeline."""

import re

_PATH_PATTERN = re.compile(r"(?:[A-Za-z]:[\\/]|/)[^\s]+")


class IngestionError(Exception):
    """Base class for controlled ingestion failures."""


class PermanentIngestionError(IngestionError):
    """Failure that will not succeed on retry (unsupported/empty/corrupt input)."""


class RetryableIngestionError(IngestionError):
    """Transient failure (embedding service, vector store, database)."""


class EmbeddingError(IngestionError):
    """Embedding generation failed."""


class VectorStoreError(IngestionError):
    """Vector store operation failed."""


class EmbeddingDimensionMismatch(PermanentIngestionError):
    """The embedding dimension does not match the vector collection."""


class RetrievalError(Exception):
    """Base class for controlled retrieval failures."""


class InvalidQueryError(RetrievalError):
    """The query or filter arguments are invalid."""


class RetrievalUnavailableError(RetrievalError):
    """A required retrieval backend failed; the request cannot be served."""


def sanitize_error_message(message, limit=1000):
    """
    Flatten error text and strip filesystem paths before persistence/logging.

    Error messages are persisted in the database and returned by the status
    API, so they must never contain local paths or stack traces.
    """
    text = " ".join(str(message or "").split())
    text = _PATH_PATTERN.sub("[path]", text)
    return text[:limit]
