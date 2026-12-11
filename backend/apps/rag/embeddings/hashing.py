"""
Deterministic feature-hashing embedder.

This provider is intentionally not a semantic model. It exists so the entire
ingestion pipeline (chunking, Qdrant indexing, reconciliation, tests) can run
without downloading multi-hundred-megabyte transformer weights. Production
deployments select the Hugging Face provider with
``RAG_EMBEDDING_PROVIDER=sentence_transformers``.
"""

import hashlib
import math
import re

from .base import BaseEmbeddingProvider

_TOKEN_PATTERN = re.compile(r"[0-9a-zA-Z_]+", re.UNICODE)
_DIGEST_SIZE = 8


class HashingEmbeddingProvider(BaseEmbeddingProvider):
    model_version = "hashing-v1"

    def __init__(self, dimension=256):
        if dimension <= 0:
            raise ValueError("Embedding dimension must be greater than zero.")
        self._dimension = int(dimension)
        self._model_name = f"local-hashing-{self._dimension}"

    @property
    def model_name(self):
        return self._model_name

    @property
    def dimension(self):
        return self._dimension

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def _embed(self, text):
        vector = [0.0] * self._dimension
        tokens = _TOKEN_PATTERN.findall((text or "").lower())
        if not tokens:
            # Keep vectors non-zero so cosine distance stays well defined.
            vector[0] = 1.0
            return vector

        for token in tokens:
            digest = hashlib.blake2b(
                token.encode("utf-8"), digest_size=_DIGEST_SIZE
            ).digest()
            index = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]
