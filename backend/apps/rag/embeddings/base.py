"""Embedding provider abstraction."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from apps.rag.errors import EmbeddingError


@dataclass(frozen=True)
class EmbeddingModelInfo:
    model_name: str
    model_version: str
    dimension: int


class BaseEmbeddingProvider(ABC):
    """
    Interface implemented by every embedding backend.

    Providers must be deterministic for the same model/version so chunk IDs and
    re-indexing remain stable. Vectors are plain lists of floats in the order of
    the input texts.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier stored with every vector."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Model/package version used to detect incompatible index builds."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Vector dimension produced by this provider."""

    @abstractmethod
    def embed_documents(self, texts):
        """Embed a batch of documents and return one vector per text."""

    def embed_query(self, text):
        return self.embed_documents([text])[0]

    def info(self):
        return EmbeddingModelInfo(
            model_name=self.model_name,
            model_version=self.model_version,
            dimension=self.dimension,
        )

    @staticmethod
    def validate_vectors(vectors, expected_dimension=None):
        if not vectors:
            raise EmbeddingError("Embedding provider returned no vectors.")

        dimension = len(vectors[0])
        if dimension <= 0:
            raise EmbeddingError("Embedding provider returned empty vectors.")
        if expected_dimension is not None and dimension != expected_dimension:
            raise EmbeddingError(
                "Embedding dimension does not match the provider configuration."
            )

        for vector in vectors:
            if len(vector) != dimension:
                raise EmbeddingError(
                    "Embedding provider returned inconsistent vector dimensions."
                )
        return dimension
