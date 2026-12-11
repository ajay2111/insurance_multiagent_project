"""
Hugging Face Sentence Transformers embedding provider.

``sentence-transformers`` (and therefore PyTorch) is an optional dependency:
the module is imported lazily so the base application, Django checks and the
default test suite do not require the model runtime. Install
``requirements-rag.txt`` to use it.
"""

import importlib
import logging
import time

from apps.rag.errors import (
    EmbeddingDimensionMismatch,
    EmbeddingError,
    PermanentIngestionError,
)

from .base import BaseEmbeddingProvider

logger = logging.getLogger("apps.rag.embeddings")


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(
        self,
        model_name,
        *,
        configured_dimension=0,
        batch_size=32,
        max_retries=3,
        retry_backoff=2,
        device=None,
    ):
        self._model_name = model_name
        self._configured_dimension = configured_dimension
        self._batch_size = max(int(batch_size), 1)
        self._max_retries = max(int(max_retries), 0)
        self._retry_backoff = max(int(retry_backoff), 0)
        self._device = device
        self._model = None
        self._model_version = ""

    @property
    def model_name(self):
        return self._model_name

    @property
    def model_version(self):
        if not self._model_version:
            try:
                self._model_version = importlib.metadata.version(
                    "sentence-transformers"
                )
            except Exception:  # pragma: no cover - packaging edge case
                self._model_version = "unknown"
        return self._model_version

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise PermanentIngestionError(
                "sentence-transformers is not installed. Install "
                "requirements-rag.txt or use a different embedding provider."
            ) from exc

        try:
            kwargs = {}
            if self._device:
                kwargs["device"] = self._device
            self._model = module.SentenceTransformer(self.model_name, **kwargs)
        except Exception as exc:
            raise EmbeddingError(
                "Embedding model could not be loaded."
            ) from exc
        return self._model

    @property
    def dimension(self):
        model = self._load_model()
        try:
            dimension = int(model.get_sentence_embedding_dimension())
        except Exception as exc:
            raise EmbeddingError(
                "Embedding model did not report a dimension."
            ) from exc

        if self._configured_dimension and dimension != self._configured_dimension:
            raise EmbeddingDimensionMismatch(
                "Configured embedding dimension does not match the model."
            )
        return dimension

    def embed_documents(self, texts):
        texts = list(texts)
        if not texts:
            return []

        model = self._load_model()
        last_error = None
        for attempt in range(self._max_retries + 1):
            try:
                vectors = model.encode(
                    texts,
                    batch_size=self._batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                )
                return [list(map(float, vector)) for vector in vectors]
            except Exception as exc:  # pragma: no cover - requires real model
                last_error = exc
                if attempt >= self._max_retries:
                    break
                delay = self._retry_backoff * (2 ** attempt)
                if delay:
                    time.sleep(delay)

        logger.error(
            "rag_embedding_failed model=%s attempts=%s",
            self.model_name,
            self._max_retries + 1,
        )
        raise EmbeddingError("Embedding generation failed.") from last_error
