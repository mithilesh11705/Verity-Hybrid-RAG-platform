# Hybrid RAG platform build plan

Dec 30, 2026 · @Mithilesh

## Goal and scope

Build a multi-tenant document question-answering service whose retrieval quality is measured, not claimed. It should show two skills: AI engineering (retrieval, reranking, evals) and backend engineering (APIs, data, queues, security, operations).

The plan assumes 10 days at about 6 focused hours a day. These are the changes to your draft:

| Your draft | Change | Why |
| --- | --- | --- |
| rank\_bm25 or Postgres FTS | BM25 inside Postgres with ParadeDB `pg_search`; FTS as fallback | rank\_bm25 holds the index in memory; Postgres FTS ranking is not BM25 |
| LangChain | Use it only for loaders and splitters | Writing retrieval and fusion yourself lets you explain them in interviews |
| Recall@5 ≥ 0.90 | Keep as a stretch target; report what you measure | The number depends on how hard your questions are |
| One golden set | 100 questions: 60 for tuning, 40 held out | Tuning and reporting on the same questions inflates the score |
| No hallucinated citations | Reject IDs that were not retrieved; separately measure whether each source supports its claim | Code can guarantee the first, not the second |
| Ingest inside the request | Background worker with job status | Large PDFs must not block the API |

**Cut first if you fall behind:** semantic chunking, then DOCX table handling, then the metrics dashboard. Never cut evals or tenant isolation.

## Architecture and tech stack

![Diagram: Ingest writes to one Postgres store that every query reads (architecture · ingest and query paths)](images/chart-f90846ea843f0195.png)

*The text below describes the image above and may be incomplete or inexact.*

+ Ingest path (background)
+ Query path (request and stream)
+ Upload API · FastAPI, returns job ID
+ Job queue · Redis + arq
+ Worker · parse, chunk, embed
+ PostgreSQL (highlighted) · pgvector + BM25 index + row-level security
+ Query API · auth, rate limit
+ Retrieval · dense + BM25
+ Fuse and rerank · RRF, cross-encoder
+ Cited answer · LLM, SSE stream
+ Upload API → Job queue
+ Job queue → Worker
+ Worker → PostgreSQL
+ PostgreSQL → Retrieval
+ Query API → Retrieval
+ Retrieval → Fuse and rerank
+ Fuse and rerank → Cited answer

Use one database for documents, vectors, keyword index and tenant rules, so there is nothing to keep in sync.

| Layer | Choice | Skill it shows |
| --- | --- | --- |
| API | FastAPI, Pydantic v2, async SQLAlchemy, Alembic | Backend: typed contracts, async I/O, migrations |
| Storage | PostgreSQL, pgvector (HNSW), `pg_search` BM25 | Backend: indexing, query plans |
| Jobs | Redis, arq | Backend: retries, idempotency |
| Isolation | API keys, Postgres row-level security | Backend: multi-tenancy, security |
| Parsing | PyMuPDF, python-docx, pdfplumber for tables | AI: data quality |
| Embeddings | bge-small-en-v1.5 (384 dimensions, 512-token limit) | AI: chunk sizing within model limits |
| Reranker | bge-reranker-base or MiniLM cross-encoder | AI: accuracy against latency |
| Generation | One LLM behind your own provider interface | AI: prompting, streaming, fallback, cost |
| Evals | Own metric code, LLM judge for faithfulness | AI: measurement |
| Operations | Docker Compose, pytest, GitHub Actions, structlog, Prometheus, Locust | Backend: testing, CI, observability, load |

## Data model and API

Every row carries a `tenant_id`, and Postgres enforces it even if application code forgets to filter.

| Table | Key columns |
| --- | --- |
| `tenants` | id, name, api\_key\_hash |
| `documents` | id, tenant\_id, filename, sha256, status, error |
| `chunks` | id, tenant\_id, document\_id, ordinal, text, page, section, strategy, token\_count, embedding vector(384) |
| `query_logs` | id, tenant\_id, question, chunk\_ids, stage latencies, tokens, cost |
| `eval_runs` | id, git\_sha, config (JSON), metrics (JSON), created\_at |

| Endpoint | Behaviour |
| --- | --- |
| `POST /v1/documents` | Validates type and size, returns 202 with a job ID; same file hash is not ingested twice |
| `GET /v1/documents/{id}` | Ingest status and error |
| `DELETE /v1/documents/{id}` | Removes the document and its chunks |
| `POST /v1/search` | Ranked chunks with scores; `strategy` = dense, bm25, hybrid or hybrid\_rerank |
| `POST /v1/query` | Streams a cited answer over server-sent events |
| `GET /healthz`, `GET /metrics` | Health and Prometheus metrics |

Suggested layout:

```text
app/
  api/         routes, auth, rate limit
  ingest/      parsers, chunkers, worker
  retrieval/   dense, bm25, fusion, rerank
  generation/  llm providers, prompts, citations
  db/          models, migrations, RLS policies
evals/         golden set, metrics, runner, results
tests/         unit, integration, tenant isolation
docker-compose.yml
.github/workflows/ci.yml
```

Two details that are easy to get wrong:

- The application must connect as a database role that is not the table owner or a superuser. Otherwise row-level security is silently skipped.
- A tenant filter can make an HNSW search return fewer than k results. Test this, and enable iterative index scans (pgvector 0.8 or later).

## Day-by-day build plan

Each day ends with something that runs and is committed. Evals come on Day 5, before any tuning.

### Day 1: Project skeleton (backend)

- [ ] Docker Compose for API, Postgres (with pgvector and `pg_search`) and Redis
- [ ] FastAPI app, typed settings with `pydantic-settings`, first Alembic migration
- [ ] GitHub Actions running ruff, mypy and pytest
- [ ] Pick a public corpus of 30–50 documents, including some with tables

Done when `docker compose up` serves `/healthz` and CI is green.

### Day 2: Tenancy and auth (backend)

- [ ] Tables, hashed API keys, request-scoped tenant context using `SET LOCAL`
- [ ] Row-level security policies and a non-owner database role
- [ ] Tests where tenant A tries to read, search and delete tenant B’s data

Done when all cross-tenant tests pass against a real Postgres (testcontainers).

### Day 3: Ingestion pipeline (backend + AI)

- [ ] Upload endpoint with size and type checks; arq worker with retries
- [ ] Parsers for PDF, DOCX, TXT and MD that keep page and section metadata
- [ ] Recursive chunking by token count; tables kept whole, with headers

Done when the corpus is ingested and re-uploading creates no duplicates.

### Day 4: Dense and keyword search (AI + backend)

- [ ] Batch embedding in the worker; HNSW index
- [ ] BM25 index and `/v1/search` with dense and bm25 strategies
- [ ] Check query plans with `EXPLAIN ANALYZE`

Done when both strategies return ranked chunks with page numbers.

### Day 5: Golden set and eval harness (AI)

- [ ] 100 questions, each labelled with the document, page and answer span, not chunk IDs
- [ ] Include exact-term, paraphrase, table, multi-chunk and unanswerable questions
- [ ] Split 60 tuning and 40 held out; write Recall@5 and MRR@5 with unit tests

Done when one command scores dense and BM25 and saves the result with the git SHA.

### Day 6: Hybrid and reranking (AI)

- [ ] Reciprocal rank fusion: sum of 1 / (60 + rank) across both lists
- [ ] Cross-encoder over the top 30 candidates, returning 5
- [ ] Time each stage

Done when a four-way comparison table exists for the tuning set.

### Day 7: Chunking experiments (AI)

- [ ] Try 256, 384 and 480 tokens with 0%, 10% and 20% overlap
- [ ] Compare recursive with semantic chunking
- [ ] Read the failed questions and group them by cause

Done when every run is logged and you can justify the chosen configuration.

### Day 8: Cited, streaming answers (AI + backend)

- [ ] Prompt that cites chunk IDs; reject IDs outside the retrieved set
- [ ] Refuse when evidence is weak; treat document text as untrusted (prompt injection)
- [ ] SSE streaming, provider timeout, retry and fallback
- [ ] Faithfulness judge, checked against 30 answers you label by hand

Done when unanswerable questions are refused and faithfulness is scored.

### Day 9: Production hardening (backend)

- [ ] Per-tenant rate limit and an embedding cache in Redis
- [ ] Structured logs with request IDs, Prometheus metrics, token and cost logging
- [ ] Locust load test; fix the slowest stage

Done when you have p50 and p99 latency at a stated concurrency and cost per query.

### Day 10: Ship

- [ ] Run the held-out 40 questions once and record the result
- [ ] CI gate that fails if retrieval metrics drop on a small fixed set
- [ ] Deploy, then write a README with the diagram, benchmark table and trade-offs
- [ ] Record a 2-minute demo

Done when a stranger can run the project from the README.

## Evaluation and benchmarks

Compare all four strategies on the same questions and configuration, and fill this table only with measured values.

| Strategy | Recall@5 | MRR@5 | p50 (ms) | p99 (ms) |
| --- | --- | --- | --- | --- |
| Dense |  |  |  |  |
| BM25 |  |  |  |  |
| Hybrid (RRF) |  |  |  |  |
| Hybrid + rerank |  |  |  |  |

- **Recall@5:** share of the needed evidence found in the top 5, averaged over answerable questions.
- **MRR@5:** average of 1 / rank of the first relevant chunk, or 0 if none is in the top 5.
- **Faithfulness:** share of claims in an answer that the cited chunks support.
- **Refusal accuracy:** share of unanswerable questions correctly refused.
- **Cost per query:** input and output tokens multiplied by the provider’s price.

With 40 held-out questions, one question moves a score by about 2.5 points. Treat small gaps as noise. p99 needs hundreds of requests, so take latency from the load test.

## Resume lines and interview prep

Use two lines, one for each half of the role, and replace every bracket with a measured number.

- **AI:** Built a hybrid RAG service (pgvector, BM25, RRF, cross-encoder) that raised Recall@5 from \[X\] to \[Y\] and MRR@5 by \[Z\]% over dense search on \[N\] held-out questions.
- **Backend:** Built a multi-tenant FastAPI and PostgreSQL backend with row-level security, async ingestion and SSE streaming; p99 \[L\] ms at \[C\] concurrent users, \[T\] tests in CI.

Be ready to answer these:

- [ ] Why RRF instead of adding the two scores?
- [ ] Why is a cross-encoder more accurate, and why not run it on every chunk?
- [ ] How does HNSW trade recall for speed, and what does tenant filtering do to it?
- [ ] How do you know the answers are faithful, and how did you check the judge?
- [ ] What happens if the worker dies halfway through a document?
- [ ] How would this change at 10 million chunks?
- [ ] Which experiment did not work, and why?
