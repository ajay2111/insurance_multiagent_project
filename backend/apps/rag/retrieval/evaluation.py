"""Reproducible retrieval evaluation over JSON datasets."""

import json
import time
from dataclasses import dataclass, field

from apps.rag.errors import RetrievalError

from .metrics import percentile, retrieval_metrics


@dataclass(frozen=True)
class EvaluationCase:
    query: str
    relevant_chunk_ids: list
    claim_id: int | None = None
    document_id: int | None = None
    page_number: int | None = None
    strategy: str | None = None
    min_score: float | None = None


def load_dataset(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    raw_cases = payload.get("cases") if isinstance(payload, dict) else payload
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError("Evaluation dataset contains no cases.")

    cases = []
    for index, raw in enumerate(raw_cases):
        if not isinstance(raw, dict):
            raise ValueError(f"Case {index} is not an object.")
        query = str(raw.get("query", "")).strip()
        relevant = raw.get("relevant_chunk_ids") or []
        if not query:
            raise ValueError(f"Case {index} is missing a query.")
        if not isinstance(relevant, list):
            raise ValueError(f"Case {index} has invalid relevant_chunk_ids.")
        cases.append(
            EvaluationCase(
                query=query,
                relevant_chunk_ids=[str(value) for value in relevant],
                claim_id=raw.get("claim_id"),
                document_id=raw.get("document_id"),
                page_number=raw.get("page_number"),
                strategy=raw.get("strategy"),
                min_score=raw.get("min_score"),
            )
        )
    return cases


@dataclass
class EvaluationOutcome:
    cases: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    latency: dict = field(default_factory=dict)
    failures: int = 0

    def as_dict(self):
        return {
            "summary": self.summary,
            "latency_ms": self.latency,
            "failures": self.failures,
            "cases": self.cases,
        }


def evaluate_retrieval(
    engine, tenant, cases, *, k_values=(5, 10), max_k=None
):
    """
    Run the real retrieval engine for every case and aggregate metrics.

    Retrieval failures are recorded per case instead of aborting the run, so a
    single outage does not invalidate an evaluation dataset.
    """
    k_values = tuple(sorted({int(k) for k in k_values}))
    if max_k is None:
        max_k = max(k_values)

    per_case = []
    latencies = []
    metric_values = {}
    failures = 0
    no_answer = 0

    for case in cases:
        started = time.perf_counter()
        try:
            result = engine.search(
                tenant,
                case.query,
                claim_id=case.claim_id,
                document_id=case.document_id,
                page_number=case.page_number,
                top_k=max(max_k, engine.config.top_k),
                strategy=case.strategy,
                min_score=case.min_score,
            )
        except RetrievalError as exc:
            failures += 1
            per_case.append(
                {
                    "query": case.query,
                    "error": "retrieval_failed",
                    "latency_ms": round(
                        (time.perf_counter() - started) * 1000, 2
                    ),
                }
            )
            continue

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        latencies.append(latency_ms)
        retrieved = [match.chunk_id for match in result.matches]
        metrics = retrieval_metrics(
            retrieved, case.relevant_chunk_ids, k_values=k_values
        )
        for name, value in metrics.items():
            metric_values.setdefault(name, []).append(value)
        if result.no_answer:
            no_answer += 1

        per_case.append(
            {
                "query": case.query,
                "retrieved_chunk_ids": retrieved,
                "relevant_chunk_ids": list(case.relevant_chunk_ids),
                "no_answer": result.no_answer,
                "degraded": result.degraded,
                "latency_ms": latency_ms,
                "metrics": {name: round(value, 6) for name, value in metrics.items()},
            }
        )

    evaluated = len(per_case) - failures
    summary = {
        name: round(sum(values) / len(values), 6)
        for name, values in metric_values.items()
        if values
    }
    summary["cases"] = len(per_case)
    summary["evaluated"] = evaluated
    summary["failures"] = failures
    summary["no_answer_rate"] = (
        round(no_answer / evaluated, 6) if evaluated else 0.0
    )

    latency = {
        "mean": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "p50": round(percentile(latencies, 0.50), 2),
        "p95": round(percentile(latencies, 0.95), 2),
        "max": round(max(latencies), 2) if latencies else 0.0,
    }

    return EvaluationOutcome(
        cases=per_case,
        summary=summary,
        latency=latency,
        failures=failures,
    )
