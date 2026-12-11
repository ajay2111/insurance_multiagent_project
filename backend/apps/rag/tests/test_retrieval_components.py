"""Unit tests for query processing, BM25, RRF, reranking, context and metrics."""

import math
import sys
from unittest.mock import patch

from django.test import SimpleTestCase

from apps.rag.errors import RetrievalError
from apps.rag.retrieval import (
    BM25Scorer,
    ContextBuilder,
    CrossEncoderReranker,
    LexicalReranker,
    RetrievalConfig,
    RetrievedChunk,
    build_query_plan,
    expand_query,
    ndcg_at_k,
    normalize_query,
    percentile,
    precision_at_k,
    reciprocal_rank,
    reciprocal_rank_fusion,
    recall_at_k,
)
from apps.rag.tests.base import RagTestBase


def chunk(
    chunk_id,
    text,
    *,
    document_id=1,
    claim_id=1,
    page=1,
    index=0,
    content_hash="",
    dense_score=None,
    sparse_score=None,
):
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        claim_id=claim_id,
        page_number=page,
        text=text,
        chunk_index=index,
        content_hash=content_hash,
        dense_score=dense_score,
        sparse_score=sparse_score,
    )


class QueryProcessingTests(SimpleTestCase):
    def test_normalizes_unicode_whitespace_and_control_characters(self):
        self.assertEqual(
            normalize_query("  H\u00e9llo\u00a0  WORLD\n\nnext  "),
            "H\u00e9llo WORLD next",
        )
        self.assertEqual(normalize_query("a\x00b\x07c"), "a b c")
        self.assertEqual(normalize_query(None), "")

    def test_query_length_is_bounded(self):
        self.assertEqual(len(normalize_query("a" * 50, max_length=10)), 10)

    def test_expansion_replaces_known_terms_only(self):
        variants = expand_query("car policy", max_variants=3)
        self.assertIn("vehicle policy", variants)
        self.assertIn("car coverage", variants)
        self.assertTrue(all("policy" in variant or "coverage" in variant for variant in variants))

    def test_expansion_is_disabled_by_flag(self):
        plan = build_query_plan("car policy", expansion=False)
        self.assertEqual(plan.variants, [])

    def test_plan_keeps_original_and_normalized(self):
        plan = build_query_plan("  Car   POLICY ")
        self.assertEqual(plan.original, "  Car   POLICY ")
        self.assertEqual(plan.normalized, "Car POLICY")
        self.assertTrue(plan.all_queries()[0] == "Car POLICY")


class BM25Tests(SimpleTestCase):
    def test_relevant_document_scores_higher(self):
        documents = [
            chunk("a", "the deductible applies to the vehicle repair"),
            chunk("b", "hospital treatment and medical expenses"),
        ]
        scorer = BM25Scorer(documents)
        scores = scorer.score(["deductible"])
        self.assertGreater(scores[0], scores[1])

    def test_rare_terms_have_higher_idf(self):
        documents = [
            chunk("a", "common rare"),
            chunk("b", "common"),
            chunk("c", "common"),
        ]
        scorer = BM25Scorer(documents)
        scores = scorer.score(["rare"])
        self.assertGreater(scores[0], 0)
        self.assertGreater(scorer.idf["rare"], scorer.idf["common"])

    def test_invalid_parameters(self):
        with self.assertRaises(RetrievalError):
            BM25Scorer([], b=1.5)
        with self.assertRaises(RetrievalError):
            BM25Scorer([], k1=-1)


class FusionTests(SimpleTestCase):
    def test_weighted_rrf_scores_and_order(self):
        dense = [
            chunk("a", "alpha", document_id=1, index=0),
            chunk("b", "beta", document_id=1, index=1),
        ]
        sparse = [
            chunk("b", "beta", document_id=1, index=1),
            chunk("c", "gamma", document_id=2, index=0),
        ]
        fused = reciprocal_rank_fusion(
            dense, sparse, k=60, dense_weight=0.5, sparse_weight=0.5
        )

        by_id = {item.chunk_id: item for item in fused}
        self.assertEqual(fused[0].chunk_id, "b")
        self.assertAlmostEqual(by_id["b"].fused_score, 0.5 / 62 + 0.5 / 61)
        self.assertAlmostEqual(by_id["a"].fused_score, 0.5 / 61)
        self.assertEqual(
            [item.rank for item in fused],
            list(range(1, len(fused) + 1)),
        )

    def test_zero_weight_retriever_is_skipped(self):
        dense = [chunk("a", "alpha")]
        fused = reciprocal_rank_fusion(
            dense, [], k=10, dense_weight=1.0, sparse_weight=0.0
        )
        self.assertEqual([item.chunk_id for item in fused], ["a"])

    def test_invalid_configuration(self):
        with self.assertRaises(RetrievalError):
            reciprocal_rank_fusion([], [], k=0)
        with self.assertRaises(RetrievalError):
            reciprocal_rank_fusion([], [], dense_weight=0, sparse_weight=0)


class RerankerTests(SimpleTestCase):
    def test_lexical_reranker_reorders_by_overlap(self):
        chunks = [
            chunk("a", "hospital treatment costs"),
            chunk("b", "vehicle deductible and policy coverage"),
        ]
        ranked = LexicalReranker().rerank(
            "vehicle deductible coverage", chunks, top_n=2
        )
        self.assertEqual(ranked[0].chunk_id, "b")
        self.assertTrue(0.0 <= ranked[0].rerank_score <= 1.0)

    def test_noop_reranker_keeps_order(self):
        chunks = [chunk("a", "one"), chunk("b", "two")]
        from apps.rag.retrieval.rerank import NoOpReranker

        self.assertEqual(
            [item.chunk_id for item in NoOpReranker().rerank("x", chunks)],
            ["a", "b"],
        )

    def test_cross_encoder_uses_model_scores(self):
        class FakeModel:
            def predict(self, pairs, batch_size=16, show_progress_bar=False):
                return [-3.0, 3.0]

        reranker = CrossEncoderReranker("fake-model")
        with patch.object(reranker, "_get_model", return_value=FakeModel()):
            ranked = reranker.rerank(
                "query",
                [chunk("a", "one"), chunk("b", "two")],
                top_n=2,
            )
        self.assertEqual(ranked[0].chunk_id, "b")
        self.assertGreater(ranked[0].rerank_score, 0.9)
        self.assertLess(ranked[1].rerank_score, 0.1)

    def test_cross_encoder_missing_dependency_is_controlled(self):
        reranker = CrossEncoderReranker("fake-model")
        with patch.dict(sys.modules, {"sentence_transformers": None}):
            with self.assertRaises(RetrievalError):
                reranker.rerank("query", [chunk("a", "one")])

    def test_cross_encoder_model_failure_is_controlled(self):
        class BrokenModel:
            def predict(self, *args, **kwargs):
                raise RuntimeError("device lost")

        reranker = CrossEncoderReranker("fake-model")
        with patch.object(reranker, "_get_model", return_value=BrokenModel()):
            with self.assertRaises(RetrievalError):
                reranker.rerank("query", [chunk("a", "one")])


class ContextBuilderTests(RagTestBase):
    def config(self, **overrides):
        values = {
            "max_context_tokens": 200,
            "max_context_chars": 800,
            "chars_per_token": 4.0,
            "snippet_chars": 100,
        }
        values.update(overrides)
        return RetrievalConfig(**values)

    def test_context_contains_citations_and_attribution(self):
        document = self.create_document(original_name="policy.pdf")
        chunks = [
            chunk(
                "c1",
                "vehicle policy coverage details",
                document_id=document.id,
                claim_id=self.claim.id,
                page=2,
            )
        ]
        built = ContextBuilder(self.config()).build(self.tenant, chunks)

        self.assertIn("[S1]", built.context)
        self.assertIn("policy.pdf", built.context)
        self.assertIn("page 2", built.context)
        self.assertEqual(len(built.citations), 1)
        self.assertEqual(built.citations[0]["document_id"], document.id)
        self.assertEqual(built.citations[0]["page_number"], 2)
        self.assertEqual(built.citations[0]["claim_id"], self.claim.id)

    def test_duplicate_chunks_are_removed(self):
        document = self.create_document()
        chunks = [
            chunk(
                "c1",
                "same content",
                document_id=document.id,
                content_hash="x" * 64,
            ),
            chunk(
                "c2",
                "same content",
                document_id=document.id,
                content_hash="x" * 64,
            ),
        ]
        built = ContextBuilder(self.config()).build(self.tenant, chunks)
        self.assertEqual(len(built.chunks), 1)
        self.assertEqual(len(built.citations), 1)

    def test_token_budget_drops_trailing_chunks(self):
        document = self.create_document()
        chunks = [
            chunk(
                f"c{index}",
                f"word {index} " * 60,
                document_id=document.id,
                index=index,
            )
            for index in range(5)
        ]
        built = ContextBuilder(
            self.config(max_context_tokens=100, max_context_chars=400)
        ).build(self.tenant, chunks)

        self.assertEqual(len(built.chunks), 1)
        self.assertGreater(built.dropped, 0)
        self.assertLessEqual(built.estimated_tokens, 100 + 20)

    def test_oversized_first_chunk_is_truncated_not_empty(self):
        document = self.create_document()
        built = ContextBuilder(
            self.config(max_context_tokens=50, max_context_chars=200)
        ).build(
            self.tenant,
            [chunk("c1", "policy " * 500, document_id=document.id)],
        )
        self.assertEqual(len(built.chunks), 1)
        self.assertTrue(built.context.endswith("\u2026"))

    def test_unknown_document_name_is_blank_not_cross_tenant(self):
        document = self.create_document(claim=self.other_claim)
        built = ContextBuilder(self.config()).build(
            self.tenant,
            [
                chunk(
                    "c1",
                    "other tenant content",
                    document_id=document.id,
                    claim_id=self.other_claim.id,
                )
            ],
        )
        self.assertEqual(len(built.chunks), 1)
        self.assertEqual(built.citations[0]["document_name"], "")


class MetricTests(SimpleTestCase):
    def test_precision_recall_mrr(self):
        retrieved = ["a", "b", "c"]
        relevant = {"b", "d"}

        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 2), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 0.5)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant), 0.5)
        self.assertEqual(precision_at_k(retrieved, relevant, 10), 0.1)

    def test_ndcg_matches_hand_computed_value(self):
        retrieved = ["a", "b", "c"]
        relevant = {"b", "d"}
        dcg = 1.0 / math.log2(3)
        idcg = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(
            ndcg_at_k(retrieved, relevant, 2), dcg / idcg
        )
        self.assertEqual(ndcg_at_k([], relevant, 5), 0.0)

    def test_empty_relevant_set(self):
        self.assertEqual(precision_at_k(["a"], [], 5), 0.0)
        self.assertEqual(recall_at_k(["a"], [], 5), 0.0)
        self.assertEqual(ndcg_at_k(["a"], [], 5), 0.0)

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            precision_at_k(["a"], ["a"], 0)

    def test_percentile(self):
        self.assertEqual(percentile([], 0.5), 0.0)
        self.assertEqual(percentile([10, 20, 30, 40], 0.5), 20)
        self.assertEqual(percentile([10, 20, 30, 40], 0.95), 40)
