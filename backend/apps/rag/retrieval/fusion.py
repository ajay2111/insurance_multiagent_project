"""Reciprocal Rank Fusion for dense and sparse result lists."""

from dataclasses import replace

from apps.rag.errors import RetrievalError


def reciprocal_rank_fusion(
    dense_hits,
    sparse_hits,
    *,
    k=60,
    dense_weight=0.7,
    sparse_weight=0.3,
):
    """
    Fuse ranked lists with weighted RRF.

    ``score = weight * 1 / (k + rank)`` where rank is 1-based. Weights make it
    possible to favour semantic or keyword evidence without mixing raw scores,
    which are not comparable (cosine vs BM25).
    """
    if k < 1:
        raise RetrievalError("RRF k must be at least 1.")
    if dense_weight < 0 or sparse_weight < 0:
        raise RetrievalError("RRF weights cannot be negative.")
    if dense_weight + sparse_weight <= 0:
        raise RetrievalError("At least one RRF weight must be positive.")

    merged = {}
    fused = {}
    for hits, weight, source in (
        (dense_hits, dense_weight, "dense"),
        (sparse_hits, sparse_weight, "sparse"),
    ):
        if weight <= 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            key = hit.key
            if key not in merged:
                merged[key] = replace(hit, source="hybrid")
            fused[key] = fused.get(key, 0.0) + weight * (1.0 / (k + rank))

    for key, score in fused.items():
        merged[key].fused_score = float(score)
        merged[key].source = "hybrid"

    ordered = sorted(
        merged.values(),
        key=lambda chunk: (
            -chunk.fused_score,
            chunk.document_id,
            chunk.chunk_index,
            chunk.chunk_id,
        ),
    )
    for rank, chunk in enumerate(ordered, start=1):
        chunk.rank = rank
    return ordered
