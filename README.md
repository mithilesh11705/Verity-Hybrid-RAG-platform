# Verity — Multi-Tenant Hybrid RAG Platform

A multi-tenant document question-answering service designed for **measured retrieval quality** and **production-grade backend engineering**.

## Architecture

```text
Ingest Path (Async)
  POST /v1/documents (202) ──► Redis + arq Queue ──► Worker (parse → chunk → embed)
                                                            │
                                                            ▼
                                              PostgreSQL 16 (ParadeDB)
                                         pgvector (HNSW) + pg_search BM25
                                           + FORCE Row-Level Security
                                                            │
Query Path (Sync / SSE)                                     ▼
  POST /v1/search · /v1/query (Auth + Rate Limit + SET LOCAL) ──► Dense + BM25
                                                            │
                                                            ▼
                                          RRF Fusion (k=60) → Cross-Encoder (30→5)
                                                            │
                                                            ▼
                                   OpenRouter LLM → Citation Validator → SSE Stream
```

## Tech Stack

| Layer | Technology |
| --- | --- |
| API | FastAPI, Pydantic v2, `pydantic-settings`, async SQLAlchemy 2.0, Alembic |
| Storage | PostgreSQL 16 (`paradedb/paradedb`: `pgvector` HNSW + `pg_search` BM25 + FTS fallback) |
| Isolation | SHA-256 hashed API keys (`hmac.compare_digest`), non-owner `verity_app` role, `FORCE ROW LEVEL SECURITY` |
| Queue & Cache | Redis 7, `arq` (retries + idempotency), embedding cache, sliding-window RPM rate limiter |
| Parsing & Chunking | PyMuPDF, `pdfplumber` (tables), `python-docx`, recursive token chunker (tables kept whole) |
| Embeddings & Reranking | `BAAI/bge-small-en-v1.5` (384-dim), `cross-encoder/ms-marco-MiniLM-L-6-v2` (default) |
| Generation | OpenRouter API (`LLMProvider` interface, SSE streaming, retries, fallback model, cost logging) |
| Evals & Observability | Custom `Recall@5`, `MRR@5`, faithfulness judge, `structlog` JSON logs, Prometheus `/metrics` |
| Quality & CI | Docker Compose, `pytest`, `testcontainers`, `ruff`, `mypy --strict`, GitHub Actions |

## Quickstart

1. **Configure environment**
   ```bash
   cp .env.example .env
   # Set OPENROUTER_API_KEY in .env
   ```

2. **Start services (Postgres + Redis + Migrations + API + Worker)**
   ```bash
   docker compose up --build
   ```

3. **Create a tenant and save its one-time API key**
   ```bash
   docker compose exec api python -m app.scripts.seed_tenant --name acme --rpm 60
   ```

4. **Upload a sample document**
   ```bash
   curl -X POST http://localhost:8000/v1/documents \
     -H "X-API-Key: vrty_..." \
     -F "file=@data/sample_corpus/sla_and_error_codes.md"
   ```

5. **Hybrid + Rerank search**
   ```bash
   curl -X POST http://localhost:8000/v1/search \
     -H "X-API-Key: vrty_..." \
     -H "Content-Type: application/json" \
     -d '{"query": "What HTTP status code applies to ERR_RATE_429?", "strategy": "hybrid_rerank", "top_k": 5}'
   ```

6. **Cited streaming answer (SSE)**
   ```bash
   curl -N -X POST http://localhost:8000/v1/query \
     -H "X-API-Key: vrty_..." \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the Enterprise Search p99 Latency SLO?", "strategy": "hybrid_rerank"}'
   ```

## Evaluation Harness

Compare all four retrieval strategies on `evals/golden_set.jsonl` and save results with the current `git_sha`:

```bash
python -m evals.runner --tenant-id <TENANT_UUID> --split tune --save-db
```

| Strategy | Recall@5 | MRR@5 | p50 (ms) | p99 (ms) |
| --- | --- | --- | --- | --- |
| Dense | — | — | — | — |
| BM25 | — | — | — | — |
| Hybrid (RRF) | — | — | — | — |
| Hybrid + rerank | — | — | — | — |

*(Populate only with measured outputs from `evals/results/` after ingesting your corpus.)*

## Testing & Quality Checks

```bash
ruff check app evals tests
mypy app evals
pytest -m "not integration"
pytest -m "integration or security"   # requires Docker for testcontainers
```
