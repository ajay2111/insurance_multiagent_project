"""Integration tests for the Phase 8 retrieval engine and evaluation runner."""

import json
import tempfile
from unittest.mock import patch

from apps.rag import services
from apps.rag.errors import RetrievalError, RetrievalUnavailableError
from apps.rag.retrieval import (
    DenseRetriever,
    EvaluationCase,
    RetrievalConfig,
    RetrievalEngine,
    SparseRetriever,
    build_query_plan,
    evaluate_retrieval,
    load_dataset,
)
from apps.rag.retrieval import engine as engine_module
from apps.rag.tests.base import RagTestBase

VEHICLE_TEXT = (
    "Vehicle collision policy deductible coverage for the insured car. "
    "The repair estimate includes body work and paint. "
) * 4
HOSPITAL_TEXT = (
    "Hospital medical treatment expenses for the insured patient. "
    "Surgery and inpatient stay are covered under the health section. "
) * 4


class RetrievalTestBase(RagTestBase):
    def config(self, **overrides):
        values = {
            "strategy": "hybrid",
            "top_k": 10,
            "candidate_k": 20,
            "dense_weight": 0.7,
            "sparse_weight": 0.3,
            "rrf_k": 60,
            "min_score": 0.0,
            "max_context_tokens": 800,
            "max_context_chars": 3000,
            "rerank_provider": "none",
            "query_expansion": False,
            "max_bm25_chunks": 1000,
        }
        values.update(overrides)
        return RetrievalConfig(**values)

    def ingest(self, text, *, claim=None, name="claim.pdf"):
        document = self.create_document(
            pages=[(1, text)], claim=claim, original_name=name
        )
        services.ingest_document(document.id)
        return document

    def engine(self, **overrides):
        return RetrievalEngine(config=self.config(**overrides))


class DenseRetrievalTests(RetrievalTestBase):
    def test_dense_returns_semantically_closer_document(self):
        vehicle = self.ingest(VEHICLE_TEXT)
        hospital = self.ingest(HOSPITAL_TEXT, name="hospital.pdf")

        hits = DenseRetriever().search(self.tenant, "vehicle deductible", limit=5)

        self.assertTrue(hits)
        self.assertEqual(hits[0].document_id, vehicle.id)
        self.assertNotIn(hospital.id, [hit.document_id for hit in hits[:1]])

    def test_dense_is_tenant_isolated(self):
        self.ingest(VEHICLE_TEXT)
        other = self.ingest(
            VEHICLE_TEXT, claim=self.other_claim, name="other.pdf"
        )

        hits = DenseRetriever().search(self.tenant, "vehicle deductible", limit=20)

        self.assertTrue(hits)
        self.assertTrue(all(hit.document_id != other.id for hit in hits))
        self.assertTrue(
            all(hit.claim_id == self.claim.id for hit in hits)
        )

    def test_dense_claim_and_document_filters(self):
        first = self.ingest(VEHICLE_TEXT)
        second = self.ingest(
            VEHICLE_TEXT, name="second.pdf"
        )

        hits = DenseRetriever().search(
            self.tenant, "vehicle deductible", limit=20, document_id=second.id
        )

        self.assertTrue(hits)
        self.assertTrue(all(hit.document_id == second.id for hit in hits))
        self.assertNotEqual(first.id, second.id)


class SparseRetrievalTests(RetrievalTestBase):
    def test_bm25_returns_keyword_match_first(self):
        vehicle = self.ingest(VEHICLE_TEXT)
        hospital = self.ingest(HOSPITAL_TEXT, name="hospital.pdf")

        hits = SparseRetriever().search(
            self.tenant,
            build_query_plan("surgery inpatient", expansion=False),
            limit=5,
        )

        self.assertTrue(hits)
        self.assertEqual(hits[0].document_id, hospital.id)
        self.assertNotEqual(hits[0].document_id, vehicle.id)

    def test_sparse_is_tenant_isolated(self):
        self.ingest(VEHICLE_TEXT)
        other = self.ingest(
            VEHICLE_TEXT, claim=self.other_claim, name="other.pdf"
        )

        hits = SparseRetriever().search(
            self.tenant,
            build_query_plan("vehicle deductible", expansion=False),
            limit=20,
        )

        self.assertTrue(hits)
        self.assertTrue(all(hit.document_id != other.id for hit in hits))

    def test_sparse_filters_by_document(self):
        first = self.ingest(VEHICLE_TEXT, name="a.pdf")
        second = self.ingest(VEHICLE_TEXT, name="b.pdf")

        hits = SparseRetriever().search(
            self.tenant,
            build_query_plan("vehicle", expansion=False),
            limit=20,
            document_id=second.id,
        )

        self.assertTrue(hits)
        self.assertTrue(all(hit.document_id == second.id for hit in hits))
        self.assertNotEqual(first.id, second.id)

    def test_sparse_no_match_returns_empty(self):
        self.ingest(VEHICLE_TEXT)
        hits = SparseRetriever().search(
            self.tenant,
            build_query_plan("xylophone", expansion=False),
            limit=5,
        )
        self.assertEqual(hits, [])


class HybridEngineTests(RetrievalTestBase):
    def test_hybrid_returns_fused_results_with_citations(self):
        document = self.ingest(VEHICLE_TEXT)

        result = self.engine().search(self.tenant, "vehicle deductible", claim_id=self.claim.id)

        self.assertFalse(result.no_answer)
        self.assertTrue(result.matches)
        self.assertTrue(result.citations)
        self.assertTrue(result.context)
        self.assertIn("[S1]", result.context)
        self.assertEqual(result.counts["dense_candidates"] > 0, True)
        self.assertEqual(result.counts["sparse_candidates"] > 0, True)
        self.assertTrue(
            all(match.claim_id == self.claim.id for match in result.matches)
        )
        self.assertTrue(
            all(match.document_id == document.id for match in result.matches)
        )
        self.assertEqual(result.citations[0]["document_name"], "claim.pdf")
        self.assertIn("total_ms", result.timings_ms)

    def test_empty_query_returns_no_answer(self):
        self.ingest(VEHICLE_TEXT)
        result = self.engine().search(self.tenant, "   ")
        self.assertTrue(result.no_answer)
        self.assertEqual(result.no_answer_reason, "empty_query")

    def test_unrelated_query_returns_no_answer_with_sparse(self):
        self.ingest(VEHICLE_TEXT)
        result = self.engine(strategy="sparse").search(
            self.tenant, "xylophone quasar"
        )
        self.assertTrue(result.no_answer)
        self.assertEqual(result.no_answer_reason, "no_results")

    def test_relevance_threshold_rejects_weak_dense_evidence(self):
        self.ingest(VEHICLE_TEXT)
        result = self.engine(strategy="dense", min_score=0.99).search(
            self.tenant, "xylophone quasar"
        )
        self.assertTrue(result.no_answer)
        self.assertEqual(result.no_answer_reason, "insufficient_evidence")

    def test_dense_filter_by_document_and_page(self):
        first = self.ingest(VEHICLE_TEXT, name="first.pdf")
        second = self.ingest(VEHICLE_TEXT, name="second.pdf")

        result = self.engine(strategy="dense").search(
            self.tenant, "vehicle deductible", document_id=second.id
        )

        self.assertTrue(result.matches)
        self.assertTrue(
            all(match.document_id == second.id for match in result.matches)
        )
        self.assertNotEqual(first.id, second.id)

    def test_hybrid_degrades_when_dense_fails(self):
        self.ingest(VEHICLE_TEXT)
        engine = self.engine(strategy="hybrid")
        with patch.object(
            engine.dense, "search", side_effect=RetrievalError("down")
        ):
            result = engine.search(self.tenant, "vehicle deductible")

        self.assertTrue(result.degraded)
        self.assertTrue(result.matches)
        self.assertEqual(result.warnings, [engine_module.DENSE_FAILED_WARNING])
        self.assertEqual(result.counts["dense_candidates"], 0)

    def test_hybrid_degrades_when_sparse_fails(self):
        self.ingest(VEHICLE_TEXT)
        engine = self.engine(strategy="hybrid")
        with patch.object(
            engine.sparse, "search", side_effect=RetrievalError("down")
        ):
            result = engine.search(self.tenant, "vehicle deductible")

        self.assertTrue(result.degraded)
        self.assertTrue(result.matches)
        self.assertEqual(result.warnings, [engine_module.SPARSE_FAILED_WARNING])

    def test_hybrid_fails_when_both_retrievers_fail(self):
        self.ingest(VEHICLE_TEXT)
        engine = self.engine(strategy="hybrid")
        with patch.object(
            engine.dense, "search", side_effect=RetrievalError("down")
        ), patch.object(
            engine.sparse, "search", side_effect=RetrievalError("down")
        ):
            with self.assertRaises(RetrievalUnavailableError):
                engine.search(self.tenant, "vehicle deductible")

    def test_dense_strategy_failure_is_not_silently_degraded(self):
        self.ingest(VEHICLE_TEXT)
        engine = self.engine(strategy="dense")
        with patch.object(
            engine.dense, "search", side_effect=RetrievalError("down")
        ):
            with self.assertRaises(RetrievalError):
                engine.search(self.tenant, "vehicle deductible")

    def test_rerank_scores_are_applied(self):
        self.ingest(VEHICLE_TEXT)
        result = self.engine(rerank_provider="lexical").search(
            self.tenant, "vehicle deductible"
        )
        self.assertTrue(result.matches)
        self.assertIsNotNone(result.matches[0].rerank_score)
        self.assertGreaterEqual(result.matches[0].rerank_score, 0.0)
        self.assertLessEqual(result.matches[0].rerank_score, 1.0)

    def test_rerank_failure_keeps_fused_results(self):
        self.ingest(VEHICLE_TEXT)
        engine = self.engine(rerank_provider="lexical")
        with patch(
            "apps.rag.retrieval.engine.get_reranker",
            side_effect=RetrievalError("model down"),
        ):
            result = engine.search(self.tenant, "vehicle deductible")

        self.assertTrue(result.matches)
        self.assertTrue(result.degraded)
        self.assertIn(engine_module.RERANK_FAILED_WARNING, result.warnings)

    def test_tenant_isolation_in_hybrid_search(self):
        self.ingest(VEHICLE_TEXT)
        other = self.ingest(
            VEHICLE_TEXT, claim=self.other_claim, name="other.pdf"
        )

        result = self.engine().search(self.tenant, "vehicle deductible")

        self.assertTrue(result.matches)
        self.assertTrue(
            all(match.document_id != other.id for match in result.matches)
        )
        self.assertTrue(
            all(match.claim_id == self.claim.id for match in result.matches)
        )

    def test_context_budget_limits_citations(self):
        self.ingest(VEHICLE_TEXT)
        result = self.engine(
            max_context_tokens=40, max_context_chars=160
        ).search(self.tenant, "vehicle deductible")

        self.assertTrue(result.matches)
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.counts["context_chunks"], 1)
        self.assertGreater(result.counts["returned"], 1)

    def test_query_expansion_is_reported(self):
        self.ingest(VEHICLE_TEXT)
        result = self.engine(query_expansion=True).search(
            self.tenant, "car deductible"
        )
        self.assertTrue(result.query_variants)
        self.assertIn("vehicle deductible", result.query_variants)


class EvaluationTests(RetrievalTestBase):
    def test_metrics_against_real_index(self):
        vehicle = self.ingest(VEHICLE_TEXT)

        relevant = list(
            vehicle.rag_chunks.filter(text__icontains="deductible").values_list(
                "chunk_id", flat=True
            )
        )
        self.assertTrue(relevant)

        cases = [
            EvaluationCase(
                query="vehicle deductible",
                relevant_chunk_ids=relevant,
                claim_id=self.claim.id,
            )
        ]
        outcome = evaluate_retrieval(
            self.engine(), self.tenant, cases, k_values=(5, 10)
        )

        self.assertEqual(outcome.failures, 0)
        self.assertEqual(outcome.summary["cases"], 1)
        self.assertIn("precision@5", outcome.summary)
        self.assertIn("ndcg@10", outcome.summary)
        self.assertIn("mean", outcome.latency)
        self.assertTrue(outcome.as_dict()["cases"][0]["retrieved_chunk_ids"])

    def test_failed_case_is_recorded_not_raised(self):
        class FailingEngine:
            config = RetrievalConfig()

            def search(self, *args, **kwargs):
                raise RetrievalError("down")

        outcome = evaluate_retrieval(
            FailingEngine(),
            self.tenant,
            [EvaluationCase(query="anything", relevant_chunk_ids=[])],
            k_values=(5,),
        )
        self.assertEqual(outcome.failures, 1)
        self.assertEqual(outcome.summary["evaluated"], 0)
        self.assertEqual(outcome.cases[0]["error"], "retrieval_failed")

    def test_load_dataset_validates_and_parses(self):
        payload = {
            "cases": [
                {
                    "query": "vehicle deductible",
                    "relevant_chunk_ids": ["abc"],
                    "claim_id": 1,
                }
            ]
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as handle:
            json.dump(payload, handle)
            path = handle.name

        cases = load_dataset(path)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].query, "vehicle deductible")
        self.assertEqual(cases[0].relevant_chunk_ids, ["abc"])

        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        ) as empty:
            json.dump({"cases": []}, empty)
            empty_path = empty.name
        with self.assertRaises(ValueError):
            load_dataset(empty_path)
