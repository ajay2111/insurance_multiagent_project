"""Tests for the embedding abstraction and providers."""

from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from apps.rag.embeddings import (
    HashingEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    get_embedding_provider,
    reset_embedding_provider,
)
from apps.rag.embeddings.base import BaseEmbeddingProvider
from apps.rag.errors import EmbeddingError, PermanentIngestionError


class HashingEmbeddingProviderTests(SimpleTestCase):
    def setUp(self):
        self.provider = HashingEmbeddingProvider(dimension=32)

    def test_dimension_and_model_metadata(self):
        self.assertEqual(self.provider.dimension, 32)
        self.assertEqual(self.provider.model_name, "local-hashing-32")
        self.assertEqual(self.provider.model_version, "hashing-v1")

    def test_embeddings_are_deterministic(self):
        first = self.provider.embed_documents(["claim policy coverage"])
        second = self.provider.embed_documents(["claim policy coverage"])
        self.assertEqual(first, second)

    def test_vectors_are_normalized(self):
        vector = self.provider.embed_query("insurance claim")
        norm = sum(value * value for value in vector) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_batch_returns_one_vector_per_text(self):
        vectors = self.provider.embed_documents(["one", "two", "three"])
        self.assertEqual(len(vectors), 3)
        self.assertTrue(all(len(vector) == 32 for vector in vectors))

    def test_empty_text_produces_a_valid_vector(self):
        vector = self.provider.embed_query("")
        self.assertEqual(len(vector), 32)
        self.assertNotEqual(sum(abs(value) for value in vector), 0)

    def test_validate_vectors_rejects_inconsistent_dimensions(self):
        with self.assertRaises(EmbeddingError):
            BaseEmbeddingProvider.validate_vectors([[0.1, 0.2], [0.3]])
        with self.assertRaises(EmbeddingError):
            BaseEmbeddingProvider.validate_vectors([])


class EmbeddingFactoryTests(SimpleTestCase):
    def tearDown(self):
        reset_embedding_provider()

    @override_settings(
        RAG_EMBEDDING_PROVIDER="hashing", RAG_HASHING_DIMENSION=16
    )
    def test_factory_builds_configured_provider(self):
        provider = get_embedding_provider()
        self.assertIsInstance(provider, HashingEmbeddingProvider)
        self.assertEqual(provider.dimension, 16)

    @override_settings(RAG_EMBEDDING_PROVIDER="unknown")
    def test_unknown_provider_is_rejected(self):
        with self.assertRaises(PermanentIngestionError):
            get_embedding_provider()


class SentenceTransformerProviderTests(SimpleTestCase):
    def test_missing_dependency_raises_permanent_error(self):
        provider = SentenceTransformerEmbeddingProvider("some-model")
        with patch(
            "importlib.import_module", side_effect=ImportError("missing")
        ):
            with self.assertRaises(PermanentIngestionError):
                provider.embed_documents(["text"])

    def test_transient_embedding_error_is_retried_then_raised(self):
        class BrokenModel:
            def __init__(self):
                self.calls = 0

            def encode(self, *args, **kwargs):
                self.calls += 1
                raise RuntimeError("backend unavailable")

        provider = SentenceTransformerEmbeddingProvider(
            "some-model", max_retries=1, retry_backoff=0
        )
        provider._model = BrokenModel()

        with self.assertRaises(EmbeddingError):
            provider.embed_documents(["text"])
        self.assertEqual(provider._model.calls, 2)
