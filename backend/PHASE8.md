# Phase 8 - Advanced Enterprise Retrieval Engine

Adds dense + sparse hybrid retrieval, Reciprocal Rank Fusion, optional
CrossEncoder reranking, token-aware context assembly and a retrieval
evaluation framework on top of the Phase 7 index.

## Architecture

```
POST /api/claims/{claim_id}/retrieval/search/
        |
        v
 RetrievalEngine (tenant + claim resolved server-side)
        |
        +-- query normalization -> conservative synonym expansion
        |
        +-- Dense retriever  (Qdrant, one collection per tenant)
        |       payload tenant_id filter + post-filter
        |
        +-- Sparse retriever (BM25 over DocumentChunk, tenant/claim scoped)
        |
        +-- Reciprocal Rank Fusion   dense_weight * 1/(k+rank)
        |                            sparse_weight * 1/(k+rank)
        |
        +-- Optional reranker (lexical or CrossEncoder)
        |
        +-- relevance threshold -> top_k
        |
        +-- ContextBuilder (dedupe, token budget, citations)
        |
        v
 matches + citations + context + no_answer + timings
```

Every stage receives a resolved tenant object. The API never accepts
`tenant_id`, and the claim is resolved through the existing object permission
before retrieval runs.

## Retrieval stages

### Dense
`DenseRetriever` embeds the normalized query with the configured provider and
calls the Phase 7 vector store with `claim_id`/`document_id`/`page_number`
filters. Results are post-filtered on `tenant_id`, so even a forged payload
cannot cross the boundary.

### Sparse (BM25)
`SparseRetriever` scores `DocumentChunk` rows for the tenant's claims:

```
idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score  = sum_t idf(t) * f(t,d)*(k1+1) /
         (f(t,d) + k1*(1 - b + b*|d|/avgdl))
```

* Stopword removal, lowercase alphanumeric tokenization.
* Query expansion variants contribute with a 0.5 weight.
* Scans at most `RAG_BM25_MAX_CHUNKS` chunks (deterministic order). This is a
  bounded in-process implementation, not a distributed search engine.

### Fusion (RRF)
Weighted Reciprocal Rank Fusion merges the two ranked lists:

```
fused(d) = dense_weight  / (k + rank_dense(d))
         + sparse_weight / (k + rank_sparse(d))
```

Raw cosine and BM25 scores are never compared; only ranks are fused. Ties are
broken by document ID, chunk index and chunk ID for deterministic output.

### Reranking
`RAG_RERANK_PROVIDER`:

* `none` - fused order only.
* `lexical` - deterministic query-term overlap + phrase bonus (dependency-free
  default/test double, labelled `lexical` in output).
* `cross_encoder` - lazy Hugging Face `sentence_transformers.CrossEncoder`;
  logits are squashed with a sigmoid so the relevance gate stays in [0, 1].

Reranking runs only on the fused candidate window (`RAG_RETRIEVAL_CANDIDATE_K`).
A reranker failure degrades to the fused order with a warning instead of
failing the request.

### Context building
* Duplicate removal by `content_hash` (or normalized-text hash for older
  chunks).
* Token/character budget: `min(RAG_CONTEXT_MAX_CHARS,
  RAG_CONTEXT_MAX_TOKENS * RAG_CONTEXT_CHARS_PER_TOKEN)`.
* One oversized first chunk is truncated rather than returning an empty
  context.
* Citations are emitted only for chunks included in the context, with
  `citation_id` (`S1`, `S2`...), document name, page, document type, score and
  snippet.
* Document names are resolved with a tenant-scoped query; an unknown or
  cross-tenant document yields a blank name, never another tenant's filename.

### No-answer behavior
* Empty query -> `no_answer_reason="empty_query"`.
* No candidates -> `"no_results"`.
* Candidates exist but all fall below `min_score` -> `"insufficient_evidence"`.
* Context budget consumed nothing -> `"context_budget_exceeded"`.

`relevance_score()` is the rerank score when present, otherwise dense cosine,
otherwise fused RRF, otherwise a bounded BM25 value, so the threshold always
operates on a comparable [0, 1] scale.

## Tenant isolation

Four independent checks:

1. Dense: per-tenant Qdrant collection + `tenant_id` payload filter.
2. Dense post-filter: payload `tenant_id` must equal the resolved tenant.
3. Sparse: `document__claim__tenant_id` in the queryset.
4. API: claim object is resolved through the existing tenant/ownership
   permission; cross-tenant and cross-customer claims return 404.

The response body never contains `tenant_id`.

## API

```
POST /api/claims/{claim_id}/retrieval/search/
Authorization: Bearer <access>
X-Tenant-ID: <tenant uuid>
Content-Type: application/json

{
  "query": "does the policy cover vehicle collision damage?",
  "top_k": 10,
  "strategy": "hybrid",          // dense | sparse | hybrid
  "document_id": 12,             // optional
  "page_number": 2,              // optional
  "min_score": 0.2               // optional, [0, 1]
}
```

Response (abridged):

```json
{
  "query": "...",
  "normalized_query": "...",
  "query_variants": ["..."],
  "strategy": "hybrid",
  "no_answer": false,
  "no_answer_reason": null,
  "degraded": false,
  "warnings": [],
  "context": "[S1] policy.pdf page 2 score 0.812\\n...",
  "citations": [
    {"citation_id": "S1", "chunk_id": "...", "document_id": 12,
     "document_name": "policy.pdf", "claim_id": 3, "page_number": 2,
     "document_type": "pdf", "score": 0.812, "snippet": "..."}
  ],
  "matches": [
    {"chunk_id": "...", "document_id": 12, "document_name": "policy.pdf",
     "claim_id": 3, "page_number": 2, "chunk_index": 4,
     "score": 0.812, "dense_score": 0.79, "sparse_score": 8.1,
     "rerank_score": null, "snippet": "...", "source": "hybrid"}
  ],
  "timings_ms": {"dense_ms": 12.4, "sparse_ms": 8.1, "total_ms": 30.2},
  "counts": {"dense_candidates": 20, "sparse_candidates": 7,
             "fused_candidates": 24, "after_threshold": 10,
             "returned": 10, "context_chunks": 5},
  "estimated_context_tokens": 731
}
```

Failures: validation -> 400, cross-tenant/cross-customer claim -> 404,
retrieval backends unavailable -> 503. Internal exception text is never
returned.

## Evaluation framework

`apps/rag/retrieval/metrics.py` implements Precision@K, Recall@K, MRR and
binary-gain NDCG@K. `evaluation.py` runs a JSON dataset through the real
engine and aggregates metrics plus mean/p50/p95 latency. Per-case retrieval
failures are recorded instead of aborting the run.

Dataset format:

```json
{
  "cases": [
    {
      "query": "vehicle collision deductible",
      "relevant_chunk_ids": ["<chunk_id>", "<chunk_id>"],
      "claim_id": 1,
      "document_id": 2,
      "page_number": 1,
      "strategy": "hybrid",
      "min_score": 0.1
    }
  ]
}
```

Command:

```powershell
python manage.py evaluate_retrieval `
  --tenant <tenant-uuid> `
  --dataset evaluation/retrieval_cases.json `
  --k 5,10 `
  --strategy hybrid `
  --output evaluation/report.json
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RAG_RETRIEVAL_STRATEGY` | `hybrid` | Default strategy |
| `RAG_RETRIEVAL_TOP_K` | `10` | Final results |
| `RAG_RETRIEVAL_CANDIDATE_K` | `30` | Per-retriever candidate window |
| `RAG_RETRIEVAL_DENSE_WEIGHT` | `0.7` | RRF dense weight |
| `RAG_RETRIEVAL_SPARSE_WEIGHT` | `0.3` | RRF sparse weight |
| `RAG_RETRIEVAL_RRF_K` | `60` | RRF smoothing constant |
| `RAG_RETRIEVAL_MIN_SCORE` | `0.0` | Relevance gate |
| `RAG_RETRIEVAL_SNIPPET_CHARS` | `500` | Citation snippet length |
| `RAG_QUERY_MAX_LENGTH` | `1000` | Query truncation |
| `RAG_QUERY_EXPANSION` | `true` | Conservative synonym expansion |
| `RAG_QUERY_MAX_VARIANTS` | `3` | Maximum expansion variants |
| `RAG_QUERY_SYNONYMS` | `{}` | JSON synonym overrides |
| `RAG_BM25_K1` | `1.5` | BM25 term saturation |
| `RAG_BM25_B` | `0.75` | BM25 length normalization |
| `RAG_BM25_MAX_CHUNKS` | `5000` | Sparse scan bound |
| `RAG_CONTEXT_MAX_TOKENS` | `1500` | Context token budget |
| `RAG_CONTEXT_MAX_CHARS` | `6000` | Context character budget |
| `RAG_CONTEXT_CHARS_PER_TOKEN` | `4.0` | Token estimator |
| `RAG_RERANK_PROVIDER` | `none` | `none` / `lexical` / `cross_encoder` |
| `RAG_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Model |
| `RAG_RERANK_TOP_N` | `10` | Reranker output window |
| `RAG_RERANK_BATCH_SIZE` | `16` | CrossEncoder batch |
| `RAG_RERANK_DEVICE` | unset | `cpu` / `cuda` |

## Files

```
apps/rag/retrieval/
  __init__.py        exports
  types.py           RetrievalConfig, RetrievedChunk, QueryPlan, results
  query.py           normalization + synonym expansion
  dense.py           Qdrant-backed retriever
  sparse.py          BM25 retriever
  fusion.py          weighted RRF
  rerank.py          NoOp / Lexical / CrossEncoder + factory
  context.py         dedupe, budget, citations
  engine.py          orchestration, degradation, no-answer, timings
  metrics.py         Precision/Recall/MRR/NDCG/percentile
  evaluation.py      dataset runner
  serializers.py     request/response schemas
apps/rag/management/commands/evaluate_retrieval.py
apps/rag/tests/test_retrieval_components.py
apps/rag/tests/test_retrieval_engine.py
apps/rag/tests/test_retrieval_api.py
```

No database migration is required by Phase 8; it reads Phase 7 data.

## Commands

```powershell
cd backend
.\venv\Scripts\python.exe manage.py check
.\venv\Scripts\python.exe manage.py test apps.rag.tests.test_retrieval_components
.\venv\Scripts\python.exe manage.py test apps.rag
```

Optional real reranker:

```powershell
.\venv\Scripts\pip.exe install -r requirements-rag.txt
$env:RAG_RERANK_PROVIDER = "cross_encoder"
```

## Tests

Phase 8 covers:

* Query normalization, truncation, deterministic expansion and disabling.
* BM25 relevance ordering, IDF behaviour, invalid parameters.
* Weighted RRF scores, rank numbering, zero-weight handling, invalid config.
* Lexical reranking, CrossEncoder fake-model reordering, missing dependency,
  model failure.
* Context citations/attribution, duplicate removal, token budget truncation,
  cross-tenant document-name isolation.
* Metric correctness (hand-computed NDCG/MRR/precision/recall), invalid K,
  percentile.
* Dense relevance, tenant isolation, claim/document filters.
* Sparse keyword relevance, tenant isolation, document filters, no match.
* Hybrid fusion, citations, empty query, no-answer paths, relevance threshold,
  document filter.
* Degraded hybrid when one retriever fails, 503 when both fail, dense-only
  failure propagation, rerank failure fallback.
* Context budget limiting citations and query expansion reporting.
* Evaluation metrics against the real index, failure recording, dataset
  loading/validation.
* API authentication, role access, cross-tenant and cross-customer 404,
  input validation, strategy override, no-answer response, 503 mapping,
  no cross-tenant vector leakage.

## Known limitations

* The default embedding provider remains the deterministic hashing provider,
  so dense relevance is lexical rather than semantic. Real semantic quality
  requires `sentence_transformers`.
* CrossEncoder reranking is implemented but was verified with a fake model;
  `sentence-transformers`/PyTorch are not installed in this environment.
* BM25 is an in-process bounded scan over `DocumentChunk`, not a distributed
  search engine and not persisted as an inverted index. Very large tenants
  need an external sparse index (for example OpenSearch) before scale-up.
* Query expansion is a small, explicit insurance thesaurus, not an LLM
  rewrite. `RAG_QUERY_SYNONYMS` can extend it.
* Retrieval is claim-scoped through the API. A cross-claim tenant search is
  available at the service layer but is not exposed publicly in this phase.
* Latency figures are from local SQLite and embedded Qdrant; they are not
  production benchmarks.
