"""Information-retrieval metrics for the Phase 8 evaluation framework."""

import math


def _require_k(k):
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")


def precision_at_k(retrieved_ids, relevant_ids, k):
    """Relevant items in the top k divided by k (standard precision@k)."""
    _require_k(k)
    relevant = set(relevant_ids or [])
    top = list(retrieved_ids or [])[:k]
    if not relevant:
        return 0.0
    return sum(1 for item in top if item in relevant) / float(k)


def recall_at_k(retrieved_ids, relevant_ids, k):
    _require_k(k)
    relevant = set(relevant_ids or [])
    if not relevant:
        return 0.0
    top = list(retrieved_ids or [])[:k]
    return sum(1 for item in top if item in relevant) / float(len(relevant))


def reciprocal_rank(retrieved_ids, relevant_ids):
    relevant = set(relevant_ids or [])
    for rank, item in enumerate(retrieved_ids or [], start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids, relevant_ids, k):
    """Binary-gain NDCG@k."""
    _require_k(k)
    relevant = set(relevant_ids or [])
    if not relevant:
        return 0.0

    top = list(retrieved_ids or [])[:k]
    dcg = 0.0
    for index, item in enumerate(top, start=1):
        gain = 1.0 if item in relevant else 0.0
        dcg += gain / math.log2(index + 1)

    ideal_count = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def percentile(values, fraction):
    """Nearest-rank percentile; deterministic and dependency-free."""
    values = sorted(float(value) for value in values)
    if not values:
        return 0.0
    if fraction <= 0:
        return values[0]
    if fraction >= 1:
        return values[-1]
    index = max(0, math.ceil(fraction * len(values)) - 1)
    return values[index]


def retrieval_metrics(retrieved_ids, relevant_ids, k_values=(5, 10)):
    metrics = {"mrr": reciprocal_rank(retrieved_ids, relevant_ids)}
    for k in k_values:
        metrics[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k)
    return metrics
