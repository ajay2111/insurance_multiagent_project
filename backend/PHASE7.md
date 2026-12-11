# Phase 7 - Enterprise RAG Ingestion Pipeline

Turns completed Phase 6 documents into a tenant-isolated vector index. PDFs
are parsed from the persisted Phase 6 page rows, cleaned, split into
page-aware chunks, embedded in batches and written to Qdrant together with
mandatory security metadata. Ingestion is asynchronous, idempotent and
recoverable.

## Architecture

```
Phase 6 processing transaction
        |
        v
 document COMPLETED -> schedule_document_ingestion()
        |                 + DocumentIngestion (PENDING)
        |                 + IngestionDispatch (PENDING, outbox)
        |                 + transaction.on_commit(...)
        v
 after DB commit
        |
        v
 dispatch_ingestion_processing(document_id)
        |  publish rag.ingest_document
        v
 RabbitMQ queue "rag"
        |
        v
 Celery worker -> atomically claim PENDING/FAILED -> PROCESSING
        |
        v
 Loader (Phase 6 pages, pypdf fallback)
        -> clean/normalize text
        -> page-aware recursive chunks (stable chunk IDs, dedupe)
        -> batch embeddings (dimension validation, retries)
        -> Qdrant upsert + stale-vector deletion
        -> DocumentChunk rows + status COMPLETED
        |
        +-- permanent error -> FAILED (sanitized message persisted)
        +-- transient error -> PENDING + Celery retry with backoff
        +-- crash/stale       -> lease-free recovery via beat sweeper
```

The task payload contains **only the document ID**. Tenant ownership is
resolved from `document.claim.tenant` in the database; a caller, API client or
LLM can never supply the tenant used for embedding, indexing or retrieval.

## Components

| Path | Responsibility |
| --- | --- |
| `apps/rag/models.py` | `DocumentIngestion`, `DocumentChunk`, `IngestionDispatch` |
| `apps/rag/services.py` | Ingestion orchestration, idempotent claims, retries, purge, tenant-scoped search |
| `apps/rag/dispatch.py` | Outbox publishing, sweeper, reconciliation, stale recovery |
| `apps/rag/tasks.py` | Celery tasks and retry policy |
| `apps/rag/loaders/` | MIME-type loader registry: PDF, HTML; DOCX/XLSX extension points |
| `apps/rag/chunking.py` | Recursive character splitter, page-aware chunking, stable IDs |
| `apps/rag/text.py` | Unicode/whitespace normalization, content hashing, chunk IDs |
| `apps/rag/embeddings/` | Provider abstraction, deterministic hashing default, lazy SentenceTransformers |
| `apps/rag/vectorstore/` | Store abstraction, Qdrant adapter, in-memory fallback |
| `apps/rag/serializers.py` | Public ingestion status (no text, paths or collections) |
| `apps/rag/admin.py` | Read-only operational admin |

## Data model

`DocumentIngestion` is one row per document (`OneToOneField`). It stores the
denormalized tenant FK (derived server-side), status, page/chunk counts,
embedding model name/version/dimension, collection name, content checksum,
retry count, sanitized error message and metadata.

`DocumentChunk` stores the canonical chunk text and metadata in the relational
database. This supports reconciliation, future BM25/hybrid retrieval and audit
without re-reading Qdrant. `chunk_id` is unique per document.

`IngestionDispatch` is the transactional outbox row (`PENDING`/`DISPATCHED`,
attempt count, last error). It is created in the same transaction as the
ingestion row, so a crash before commit leaves no orphan message.

## Chunking and identifiers

* Text is normalized: NUL/control characters removed, Unicode whitespace
  collapsed, blank lines limited, `\r\n` unified.
* Splitting is recursive (paragraph -> line -> sentence -> word -> character)
  with configurable `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP`.
* Chunks never span pages; `page_number` is always a real Phase 6 page.
* `chunk_id = sha256(tenant_id:document_id:page_number:chunk_index:content_hash)`.
  Re-indexing unchanged content produces identical IDs and point IDs, so
  Qdrant upserts are idempotent. Changed content yields new IDs and the old
  point IDs are deleted.
* Exact duplicate chunk text within a document is skipped and counted in
  ingestion metadata (`duplicates_removed`).

## Tenant isolation

Two independent layers:

1. **Physical isolation** - one Qdrant collection per tenant:
   `rag_<tenant-uuid-hex>`. A search can only read the collection of the
   tenant passed by the server.
2. **Payload isolation** - every point carries `tenant_id` and every
   operation applies an equality filter on it. The adapter rejects points
   whose payload `tenant_id` does not match the collection tenant, which
   prevents metadata spoofing.

Required payload fields on every vector:

```
tenant_id, claim_id, document_id, chunk_id, page_number,
document_type, embedding_model, created_at
```

Additional fields: `chunk_index`, `char_count`, `content_hash`, `text`.

Qdrant point ID: `uuid5(NAMESPACE_URL, "<tenant>:<document>:<chunk_id>")`.

## Reliability

* **Idempotent ingestion** - the ingestion row is claimed with a conditional
  `UPDATE ... WHERE status IN (...)`; duplicate task delivery skips work.
* **Duplicate delivery** - a replayed task for unchanged content detects the
  matching checksum/chunk count/vector count and refreshes state without
  re-embedding.
* **Partial failure** - vectors are upserted before the relational commit.
  If the DB commit fails, old chunks are preserved and the row returns to
  `PENDING`; the retry completes the state. Stale vectors from a previous
  version are deleted only after the new upsert succeeds.
* **Retry budget** - the attempt counter is persisted on
  `DocumentIngestion`, so Celery retries, outbox sweeps and stale recovery
  share one budget. Exhaustion marks the row `FAILED` with a stable message.
* **Outbox sweeper** - `rag.dispatch_pending_ingestions` republishes rows still
  `PENDING` after a broker failure.
* **Reconciliation** - `rag.reconcile_ingestions` creates missing ingestion and
  outbox rows for completed documents, and re-creates a missing outbox row for
  pending/failed ingestion rows. It never re-indexes a purged document.
* **Stale recovery** - `rag.recover_stale_ingestions` requeues rows left
  `PROCESSING` past `RAG_INGESTION_STALE_SECONDS` (worker crash) and fails
  them once the retry budget is exhausted.

## API

```
GET    /api/claims/{claim_id}/documents/{document_id}/ingestion/
POST   /api/claims/{claim_id}/documents/{document_id}/ingestion/reindex/
DELETE /api/claims/{claim_id}/documents/{document_id}/ingestion/
Authorization: Bearer <access>
X-Tenant-ID: <tenant uuid>
```

* `GET` - ingestion status; any role that may read the claim.
* `POST` - forced re-index of a `COMPLETED` document; admin/underwriter.
* `DELETE` - purge vectors and chunk rows; admin only.

The status payload excludes chunk text, filesystem paths, collection names and
checksums. All endpoints go through the existing claim object permission, so a
document of another tenant or another customer's claim returns 404.

`apps/rag/services.py::semantic_search(tenant, query, ...)` is the
tenant-scoped retrieval entry point reserved for Phase 8; no public search
endpoint is exposed yet.

## Celery tasks

| Task | Schedule | Purpose |
| --- | --- | --- |
| `rag.ingest_document` | on demand | Ingest one document |
| `rag.dispatch_pending_ingestions` | 60 s | Outbox sweeper |
| `rag.reconcile_ingestions` | 300 s | Reconcile ingestion/outbox rows |
| `rag.recover_stale_ingestions` | 300 s | Requeue crashed processing rows |

`rag.*` tasks are routed to the `rag` queue; the worker consumes
`-Q documents,rag`.

## Environment variables

| Variable | Default | Notes |
| --- | --- | --- |
| `RAG_AUTO_INGEST` | `true` | Schedule ingestion after document processing |
| `RAG_CHUNK_SIZE` | `1000` | Characters per chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Must be smaller than chunk size |
| `RAG_EMBEDDING_PROVIDER` | `hashing` | `hashing` or `sentence_transformers` |
| `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face model |
| `RAG_EMBEDDING_DIMENSION` | `0` | `0` = model native dimension |
| `RAG_HASHING_DIMENSION` | `256` | Deterministic default provider |
| `RAG_EMBEDDING_BATCH_SIZE` | `32` | Embedding batch size |
| `RAG_EMBEDDING_MAX_RETRIES` | `3` | Provider-level retries |
| `RAG_EMBEDDING_RETRY_BACKOFF` | `2` | Seconds, exponential |
| `RAG_EMBEDDING_DEVICE` | unset | e.g. `cpu`, `cuda` |
| `RAG_VECTOR_STORE` | `qdrant` | `qdrant` or `memory` |
| `RAG_QDRANT_URL` | empty | e.g. `http://qdrant:6333` |
| `RAG_QDRANT_LOCATION` | `:memory:` | Embedded mode when URL is empty |
| `RAG_QDRANT_API_KEY` | empty | Qdrant Cloud / secured server |
| `RAG_QDRANT_TIMEOUT` | `10` | Seconds |
| `RAG_COLLECTION_PREFIX` | `rag_` | Collection name prefix |
| `RAG_INGESTION_MAX_RETRIES` | `3` | Shared persisted budget |
| `RAG_INGESTION_RETRY_BACKOFF` | `5` | Seconds, exponential, capped at 300 |
| `RAG_INGESTION_STALE_SECONDS` | `1800` | Processing lease timeout |
| `RAG_SEARCH_DEFAULT_LIMIT` | `10` | Retrieval default |

## Migrations

```
python manage.py migrate rag
```

`rag.0001_initial` creates `DocumentIngestion`, `DocumentChunk` and
`IngestionDispatch`. It depends on `claims.0004_backfill_pending_document_dispatches`.

## Docker Compose

A `qdrant` service (`qdrant/qdrant:v1.12.4`) is added with a persistent
`qdrant_data` volume and a health check. `backend`, `celery-worker` and
`celery-beat` wait for it to become healthy. The worker consumes
`documents,rag`.

## Commands (Windows PowerShell, native)

```powershell
cd backend
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py check

# worker (both queues) and beat
.\venv\Scripts\celery.exe -A config worker -l info -Q documents,rag
.\venv\Scripts\celery.exe -A config beat -l info
```

Optional production embeddings:

```powershell
cd backend
.\venv\Scripts\pip.exe install -r requirements-rag.txt
$env:RAG_EMBEDDING_PROVIDER = "sentence_transformers"
```

## Tests

```
python manage.py test apps.rag
python manage.py test apps
```

Phase 7 test coverage:

* Text normalization, content hashing and stable chunk IDs.
* Recursive chunking, overlap, size limits, invalid configuration,
  page boundaries, duplicate removal, chunk metadata.
* Hashing provider determinism/normalization, factory selection, unknown
  provider, missing SentenceTransformers dependency, provider retry.
* Qdrant collection creation/idempotency, dimension mismatch, required
  payload validation, tenant-spoof rejection, tenant-isolated search,
  metadata filters, point listing, document/point deletion, score threshold.
* In-memory fallback store isolation and deletion.
* Successful ingestion, page metadata, vector payload completeness, empty
  document, unsupported MIME type, unprocessed document, missing document.
* Duplicate ingestion, re-index with unchanged/changed content, embedding and
  vector store failures, DB failure after upsert, partial-failure preservation,
  purge.
* Outbox scheduling after commit, sweeper publishing, publish failure,
  reconciliation of missing ingestion/outbox rows, stale recovery within and
  beyond the retry budget, force dispatch.
* Celery task success, permanent failure, retry-then-success, retry
  exhaustion, duplicate delivery.
* API authentication, role permissions, tenant isolation, cross-customer
  isolation, re-index after commit, purge.

Verified results:

```
manage.py test apps.rag       75 tests, OK
manage.py test apps           156 tests, OK
manage.py check               no issues
makemigrations --check        no changes detected
spectacular --validate        valid schema
docker compose config --quiet OK
```

## Current limitations

* The default `hashing` provider is deterministic and dependency-free but is
  **not semantically meaningful**. Production/quality retrieval must select
  `sentence_transformers` and install `requirements-rag.txt`.
* `sentence-transformers`/PyTorch were not installed in this environment, so
  the real model path is covered by unit tests with a fake model, not by a
  live model run.
* DOCX and XLSX loaders are registered extension points that fail permanently
  with a clear message; only PDF (Phase 6 pages, pypdf fallback) and HTML are
  parsed.
* No OCR: image-only PDFs that produced no Phase 6 text are `FAILED`.
* Retrieval quality features (BM25, hybrid search, reranking, RRF, query
  rewriting) are intentionally deferred to Phase 8. Phase 7 exposes only a
  tenant-scoped `semantic_search` service function.
* Qdrant embedded `:memory:` mode is process-local and non-persistent; it is
  used by the test suite and local development, not production.
* Docker live services (Qdrant, RabbitMQ, Redis, worker) were not executed in
  this environment because the Docker daemon was unavailable; only
  `docker compose config` was validated.
* Qdrant collection dimension is fixed at first ingestion. Switching embedding
  models to one with a different dimension requires a re-index into a new
  collection (migration tooling is not implemented).
