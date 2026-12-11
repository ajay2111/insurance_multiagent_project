# Phase 6 — Asynchronous Claim Document Processing

Celery + RabbitMQ + Redis pipeline for claim documents. Uploads return
immediately; workers extract PDF text page by page and persist processing
status.

## Architecture

```
POST /api/claims/{id}/documents/
        |
        v
 Django request -> validate -> save ClaimDocument (PENDING)
        |                       + DocumentProcessingDispatch (PENDING, outbox)
        |                       + transaction.on_commit(...)
        v
 after DB commit
        |
        v
 dispatch_document_processing(document_id)
        |  publish claims.process_document
        v
 RabbitMQ queue "documents"
        |
        v
 Celery worker -> atomically claim PENDING -> PROCESSING
        |
        v
 pypdf extraction -> ClaimDocumentPage rows -> COMPLETED
        |
        +-- permanent error (corrupt/empty/missing/unsupported) -> FAILED
        +-- transient error -> PENDING + Celery retry with exponential backoff
```

The task payload contains **only the document ID**. The document and its tenant
are always resolved from the database, so a task cannot be pointed at another
tenant's document by an external caller.

## Processing flow

1. API validates the upload (extension, magic bytes, size) and stores the file
   under a private UUID path.
2. `ClaimDocument` is saved as `PENDING`.
3. A `DocumentProcessingDispatch` (transactional outbox) row is inserted in the
   same transaction.
4. `transaction.on_commit()` publishes `claims.process_document`, so a worker
   can never see a row before it is committed.
5. The worker performs an atomic conditional update
   `PENDING -> PROCESSING` (safe on SQLite and PostgreSQL) and calls the
   extractor registered for the server-detected MIME type.
6. Extracted pages are written inside one transaction; the document becomes
   `COMPLETED` with `page_count`, metadata and timestamps.
7. Permanent failures become `FAILED`. Transient failures return to `PENDING`
   and are retried by Celery with exponential backoff.

## Status API

```
GET /api/claims/{claim_id}/documents/{document_id}/status/
Authorization: Bearer <access>
X-Tenant-ID: <tenant-uuid>
```

Response fields: `id`, `status`, `retry_count`, `uploaded_at`,
`processing_completed_at`, `page_count`, `error`.

The endpoint applies the existing authentication, tenant isolation, customer
ownership and RBAC rules. It never returns extracted text, filesystem paths or
stack traces.

## Celery tasks

| Task name | Purpose | Queue |
|---|---|---|
| `claims.process_document` | Extract one claim document | `documents` |
| `claims.dispatch_pending_documents` | Outbox sweeper, every 60s | `documents` |
| `claims.recover_stale_documents` | Recover crashed workers, every 300s | `documents` |

`claims.process_document` uses late acknowledgement (`acks_late=True`),
`reject_on_worker_lost=True`, prefetch multiplier `1`, and process-level
soft/hard time limits (240s / 300s by default).

## Environment variables

| Variable | Default |
|---|---|
| `CELERY_BROKER_URL` | `amqp://guest:guest@localhost:5672//` |
| `CELERY_RESULT_BACKEND` | `redis://localhost:6379/0` |
| `CELERY_WORKER_CONCURRENCY` | `2` |
| `CELERY_TASK_SOFT_TIME_LIMIT` | `240` |
| `CELERY_TASK_TIME_LIMIT` | `300` |
| `CELERY_BROKER_CONNECTION_TIMEOUT` | `4` |
| `CLAIM_DOCUMENT_MAX_RETRIES` | `3` |
| `CLAIM_DOCUMENT_RETRY_BACKOFF` | `5` |
| `CLAIM_DOCUMENT_STALE_PROCESSING_SECONDS` | `900` |
| `CELERY_TASK_ALWAYS_EAGER` | `false` |
| `DJANGO_LOG_LEVEL` | `INFO` |

`CELERY_TASK_ALWAYS_EAGER=true` is for local debugging/tests only; it makes
`.delay()` execute in-process and bypasses the broker.

## Run everything with Docker Compose

From the repository root:

```bash
docker compose up --build
```

Services:

| Service | Port | Purpose |
|---|---|---|
| `backend` | 8000 | Django API (runs migrations first) |
| `celery-worker` | — | Document extraction worker |
| `celery-beat` | — | Outbox sweeper schedule |
| `rabbitmq` | 5672, 15672 | Broker + management UI |
| `redis` | 6379 | Result backend |

RabbitMQ management UI: <http://localhost:15672>
(user `insurance`, password `insurance_dev_password`).

Default compose broker URL (inside the network):

```
amqp://insurance:insurance_dev_password@rabbitmq:5672//
```

The default settings use `guest:guest@localhost`. To run Django/Celery
natively against the Compose broker, export the matching URL:

```powershell
$env:CELERY_BROKER_URL = "amqp://insurance:insurance_dev_password@localhost:5672//"
$env:CELERY_RESULT_BACKEND = "redis://localhost:6379/0"
```

## Run services natively (Windows PowerShell)

Terminal 1 — infrastructure:

```powershell
docker compose up rabbitmq redis
```

Terminal 2 — Django:

```powershell
cd backend
.\venv\Scripts\python.exe manage.py migrate
.\venv\Scripts\python.exe manage.py runserver
```

Terminal 3 — worker:

```powershell
cd backend
$env:CELERY_BROKER_URL = "amqp://insurance:insurance_dev_password@localhost:5672//"
$env:CELERY_RESULT_BACKEND = "redis://localhost:6379/0"
.\venv\Scripts\python.exe -m celery -A config worker -l info -Q documents --pool=solo
```

On native Windows, use `--pool=solo` (Celery's prefork pool is not reliable
there). Docker runs on Linux and can use the default prefork pool with
`--concurrency`.

Terminal 4 — beat (outbox sweeper):

```powershell
cd backend
$env:CELERY_BROKER_URL = "amqp://insurance:insurance_dev_password@localhost:5672//"
$env:CELERY_RESULT_BACKEND = "redis://localhost:6379/0"
.\venv\Scripts\python.exe -m celery -A config beat -l info
```

## Tests

Unit tests use eager execution (`Task.apply()`), so RabbitMQ and Redis are not
needed:

```powershell
cd backend
.\venv\Scripts\python.exe manage.py test apps.claims.test_processing -v 2
.\venv\Scripts\python.exe manage.py test apps -v 1
```

Broker-backed integration testing is manual and is **not** part of the default
test suite:

1. Start RabbitMQ, Redis, Django and the worker.
2. Upload a sample PDF via `POST /api/claims/{id}/documents/`.
3. Watch worker logs for `claim_document_completed`.
4. Poll the status endpoint until `COMPLETED` or `FAILED`.
5. Kill the worker mid-task and confirm the message is redelivered and the
   document is not duplicated (the atomic claim and page replace make this
   idempotent).

## Worker health

```powershell
docker compose ps
docker compose exec celery-worker celery -A config inspect ping
docker compose exec celery-worker celery -A config inspect active
docker compose logs -f celery-worker
```

RabbitMQ: <http://localhost:15672> → Queues → `documents`.

## Reliability and delivery semantics

- **At-least-once delivery.** RabbitMQ may redeliver a message after a worker
  crash or connection loss. The worker only transitions `PENDING` documents,
  so a duplicate delivery is skipped once processing has started/finished.
- **Idempotent page storage.** Page rows are deleted and re-created in one
  transaction before the document becomes `COMPLETED`.
- **Retries.** Transient errors retry up to `CLAIM_DOCUMENT_MAX_RETRIES` with
  exponential backoff: `backoff * 2**retry`, capped at 300 seconds.
- **Permanent failures.** Corrupt, empty, unreadable, unsupported or missing
  files become `FAILED` and are not retried.
- **Commit/publish gap.** `transaction.on_commit()` avoids publishing before the
  database commits, but it does not guarantee the broker publish itself. A
  `DocumentProcessingDispatch` outbox row is committed with the document and a
  periodic sweeper republishes rows still marked `PENDING`.
- **Duplicate publishes** are possible if the broker accepted a message but the
  subsequent `DISPATCHED` update failed. This is harmless because processing is
  idempotent.
- **Exactly-once is not claimed.** True exactly-once requires a broker/Django
  transaction coordinator, which RabbitMQ does not provide. The system is
  at-least-once with idempotent consumers.
- **Worker crash.** `acks_late` + `reject_on_worker_lost` requeue the message;
  the redelivered task skips a document that is still marked `PROCESSING`.
  Every 5 minutes `claims.recover_stale_documents` moves documents whose
  processing window exceeded `CLAIM_DOCUMENT_STALE_PROCESSING_SECONDS` back to
  `PENDING` and republishes them through the outbox. Once the retry budget is
  exhausted the document is marked `FAILED`. This prevents a crash from leaving
  a document stuck forever.

## Logging

Processing logs are key/value structured and include task ID, document ID,
claim ID, tenant ID, status, duration, retry count and a sanitized failure
reason. Document contents and personal data are never logged. Code-level
exceptions are logged with stack traces for operators but are not returned to
API clients.

## Current limitations

- Only PDF extraction is implemented. The extractor interface is ready for
  DOCX and OCR implementations; unsupported formats fail explicitly.
- Scanned/image-only PDFs without a text layer fail as "no extractable text"
  until OCR is added.
- No antivirus scanning, no download endpoint and no public media route.
- Docker Compose runs SQLite so backend, worker and beat share a bind-mounted
  file. Use PostgreSQL for real concurrent production workloads; the atomic
  conditional update works on both.
- No dead-letter queue/alerting yet; terminal failures are visible through the
  status API and worker logs.
- Celery results are stored in Redis but are not used as the source of truth;
  `ClaimDocument` is authoritative.
- Broker-backed integration tests and OpenTelemetry export were not run in this
  phase.
