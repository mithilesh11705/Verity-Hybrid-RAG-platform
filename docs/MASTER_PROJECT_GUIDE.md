# Verity — Master Project, Architecture & Interview Preparation Guide

---

## 1. Project Details

### What the Project Does
**Verity** is a multi-tenant **Hybrid Retrieval-Augmented Generation (RAG)** platform that ingests unstructured documents (`.pdf`, `.docx`, `.md`, `.txt`), indexes them for both semantic (vector) and lexical (BM25) search inside a single PostgreSQL database, fuses and reranks results, and streams grounded, citation-validated answers over Server-Sent Events (SSE).

Every tenant's data is isolated at the database engine level via **PostgreSQL Row-Level Security (RLS)**, and retrieval quality is measured reproducibly using a golden-set evaluation harness (`Recall@5`, `MRR@5`, `Refusal Accuracy`, and LLM-as-judge `Faithfulness`).

### Why It Was Built
Most demo RAG projects fail in production and interviews for three reasons:
1. **No measurement:** They claim "good answers" without measuring retrieval (`Recall@k`, `MRR@k`) or separating tuning questions from held-out evaluation questions.
2. **Naive retrieval:** Pure dense vector search misses exact error codes, SKUs, and identifiers, while pure keyword search misses paraphrases.
3. **Weak backend engineering:** In-request synchronous PDF parsing blocks API workers, dual databases (e.g. Postgres + Pinecone) drift out of sync, and tenant isolation relies solely on `WHERE tenant_id = ...` application filters that one forgotten clause can leak.

Verity was built to demonstrate **both** halves of production AI engineering:
- **AI Engineering:** Custom hybrid retrieval (dense + BM25 + RRF + cross-encoder reranking), table-preserving chunking within embedding token limits, prompt-injection fencing, deterministic citation validation, and automated evaluation.
- **Backend Engineering:** Async FastAPI, `arq` + Redis background jobs with idempotent retries, single-store PostgreSQL with `FORCE ROW LEVEL SECURITY` and a non-owner DB role, sliding-window rate limiting, SSE streaming, structured JSON logging, Prometheus metrics, strict `mypy` typing, and Testcontainers CI.

---

## 2. Tech Stack & Architectural Decisions

### Technologies Used

| Layer | Technology | Role in Verity |
| --- | --- | --- |
| **API & Validation** | FastAPI, Uvicorn, Pydantic v2, `pydantic-settings` | Typed async HTTP contracts, OpenAPI docs, SSE streaming, validated env config |
| **Database & Search** | PostgreSQL 16 (`paradedb/paradedb:0.28.5-pg16`), `pgvector` (HNSW), `pg_search` (BM25) + GIN `tsvector` fallback | Single source of truth for tenants, documents, chunks, vectors, BM25 index, query logs, and eval runs |
| **ORM & Migrations** | Async SQLAlchemy 2.0 (`asyncpg`), Alembic | Non-blocking DB I/O and versioned schema + RLS policy migrations |
| **Queue & Cache** | Redis 7, `arq` | Async document ingestion queue with retries, 7-day embedding cache, per-tenant sliding-window rate limiter |
| **Security & Tenancy** | SHA-256 API keys (`hmac.compare_digest`), Postgres `FORCE ROW LEVEL SECURITY`, `verity_app` (`NOSUPERUSER NOBYPASSRLS`) | Defense-in-depth multi-tenant isolation |
| **Document Parsing** | PyMuPDF (`fitz`), `pdfplumber`, `python-docx`, custom MD/TXT parser | Extracts page numbers, section headings, and intact Markdown tables |
| **Chunking** | `tiktoken` (`cl100k_base`), `langchain-text-splitters` (`RecursiveCharacterTextSplitter`) | Token-bounded chunking (384 tokens, 48 overlap) keeping tables whole under 496 tokens |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (384-dim, 512-token limit) via `sentence-transformers` + `HashEmbedder` (CI) | Local semantic embeddings with BGE asymmetric query prefix |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (configurable to `BAAI/bge-reranker-base`) + `LexicalReranker` (CI) | Joint `(query, chunk)` scoring over top-30 RRF candidates → top 5 |
| **LLM Generation** | OpenRouter API (`httpx` async SSE streaming) behind `LLMProvider` Protocol + `StubLLMProvider` (CI) | Free-tier default (`google/gemma-4-31b-it:free` + `openrouter/free` fallback), retries, token/cost tracking |
| **Observability** | `structlog`, `prometheus-client`, `X-Request-ID` middleware | JSON logs bound to `request_id` & `tenant_id`, stage latency histograms, token/cost counters |
| **Testing & CI** | `pytest`, `pytest-asyncio`, `testcontainers`, `ruff`, `mypy --strict`, GitHub Actions | Automated lint, format, strict type check, unit tests, and real-Postgres RLS isolation tests |

---

### Core Project Q&A (Ready-to-Use Answers)

#### 1. What is your contribution?
End-to-end architecture and implementation across all layers:
- Designed the PostgreSQL schema, Alembic migrations, `FORCE ROW LEVEL SECURITY` policies, and non-owner `verity_app` role (`alembic/versions/`).
- Built the async ingestion pipeline: SHA-256 deduplication, `arq` worker with retries and atomic chunk replacement, table-preserving parsers, and Redis-cached batched BGE embeddings (`app/ingest/`).
- Implemented the 4-strategy retrieval engine from scratch (pgvector HNSW with iterative scan, `pg_search` BM25 with FTS fallback, Reciprocal Rank Fusion, and cross-encoder reranking) (`app/retrieval/`).
- Built the OpenRouter SSE streaming service with untrusted-context XML fencing, deterministic citation ID validation, weak-evidence refusal, and `query_logs` cost tracking (`app/generation/`).
- Created the evaluation harness (`Recall@5`, `MRR@5`, `Refusal Accuracy`, LLM-as-judge `Faithfulness`), 10-document sample corpus, 30-question `tune`/`holdout` golden set, and GitHub Actions CI (`evals/`, `tests/`).

#### 2. Problems You Faced & How You Solved Them

| Problem | Root Cause | Solution Implemented |
| --- | --- | --- |
| **Small-tenant HNSW recall starvation** | Standard HNSW visits `ef_search` global neighbors *before* applying the tenant RLS filter, returning `< top_k` chunks for small tenants. | Enabled `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` per query in `app/db/rls.py` (`pgvector >= 0.8`) so graph traversal continues until `k` tenant-matching chunks are found. |
| **Postgres RLS silently bypassed** | Table owners and superusers bypass RLS by default in PostgreSQL. | Separated `DATABASE_ADMIN_URL` (migrations) from `DATABASE_URL` (`verity_app` role with `NOSUPERUSER NOBYPASSRLS`) and enabled `FORCE ROW LEVEL SECURITY` on `documents`, `chunks`, and `query_logs`. |
| **Connection-pool tenant leakage** | Setting session-level GUCs on pooled asyncpg connections leaks tenant context to the next request. | Used `SELECT set_config('app.current_tenant_id', :tid, true)` (`is_local = true`) inside `async with session.begin():` so Postgres automatically clears tenant state on commit/rollback. |
| **Worker crash mid-ingestion** | Partial chunks could remain if a worker failed between embedding and completion. | Wrapped chunk replacement in one transaction (`DELETE FROM chunks WHERE document_id = ...` before `add_all`) and configured `arq` `max_tries = 3`. |
| **Table fragmentation** | Standard recursive character splitters break Markdown/PDF tables across chunks, separating headers from values. | Extracted tables intact (`pdfplumber` for PDF, custom table detector for MD) and kept tables `< 496` tokens whole with their section header prepended. |
| **Async event-loop blocking & CI strictness** | Blocking `pathlib` I/O, CPU-bound PDF parsing/ML inference, and untyped third-party libraries broke `ruff` (`ASYNC240`) and `mypy --strict` in CI. | Offloaded file I/O and ML/PDF calls to `asyncio.to_thread`, switched `redis.asyncio.from_url` to typed `Redis.from_url`, annotated `_model: object | None`, and verified real-Postgres RLS in CI with Testcontainers. |

#### 3. Key Technical Decisions & Trade-Offs

- **Single PostgreSQL store vs. Postgres + dedicated Vector DB:** Eliminates dual-write sync bugs, distributed transactions, and cross-service latency. Trade-off: at 10M+ chunks, you would shard/partition or offload to a dedicated vector cluster.
- **Custom retrieval & RRF vs. LangChain retrieval chains:** Used `langchain-text-splitters` only for splitting; wrote dense, BM25, RRF, and reranking directly in SQL + Python for full control over `EXPLAIN ANALYZE`, stage latencies, and interview explainability.
- **RRF (`1 / (60 + rank)`) vs. weighted sum of scores:** Cosine similarity (`[-1, 1]`) and BM25 scores (`[0, ∞)`) have incompatible scales. Rank-based RRF requires no score normalization or fragile weight tuning.
- **Cross-encoder on top-30 only vs. full corpus:** Cross-encoders jointly attend over `(query, chunk)` tokens (much more accurate than bi-encoder dot products) but are $O(N)$ per query. Running `MiniLM` on 30 RRF candidates keeps rerank latency practical while capturing high recall from stage 1.
- **Code-enforced citations + separate Faithfulness judge:** Regex/set validation in `app/generation/citations.py` *guarantees* zero hallucinated chunk IDs, while `evals/judge.py` separately measures whether the cited chunk actually supports the claim.

---

## 3. Interview-Related Brief

### 30-Second Elevator Pitch
> "I built **Verity**, a multi-tenant Hybrid RAG platform in FastAPI and PostgreSQL. Instead of syncing a separate vector database, it uses ParadeDB (`pgvector` HNSW + `pg_search` BM25) inside a single Postgres instance enforced by Row-Level Security and a non-owner DB role. Documents are ingested asynchronously via Redis and `arq`, retrieved with dense + BM25 + Reciprocal Rank Fusion + cross-encoder reranking, and streamed over SSE with strict citation validation. I also built a reproducible `tune`/`holdout` evaluation harness measuring `Recall@5`, `MRR@5`, refusal accuracy, and LLM-as-judge faithfulness."

### 2-Minute Architecture Walkthrough
1. **Tenancy & Auth:** Requests authenticate via SHA-256 hashed `vrty_` API keys (`hmac.compare_digest`), pass a Redis sliding-window rate limiter, and bind `app.current_tenant_id` per transaction via parameterized `set_config(..., is_local=true)` under a `NOBYPASSRLS` role.
2. **Async Ingestion:** `POST /v1/documents` validates size/type, deduplicates by `(tenant_id, sha256)`, and enqueues an `arq` job (`202 Accepted`). The worker parses PDFs (`PyMuPDF` + `pdfplumber` tables), DOCX, MD, and TXT, chunks to 384 tokens (keeping tables intact), caches/computes 384-dim `bge-small-en-v1.5` embeddings, and atomically replaces chunks.
3. **Hybrid Retrieval:** `POST /v1/search` supports `dense`, `bm25`, `hybrid`, and `hybrid_rerank`. Dense uses HNSW with `hnsw.iterative_scan = 'relaxed_order'`; BM25 uses `pg_search` (falling back to Postgres `ts_rank_cd`); RRF fuses top-30 from each; a cross-encoder reranks to top-5.
4. **Grounded SSE Generation:** `POST /v1/query` checks `MIN_EVIDENCE_SCORE` (refusing weak evidence before calling the LLM), wraps chunks in untrusted `<context>` XML tags, streams tokens from OpenRouter (`LLMProvider` interface with retries & fallback), strips any unretrieved `[uuid]` citations, and logs latencies, tokens, and cost to `query_logs`.

### Resume Bullet Templates *(replace brackets with your measured `evals.runner` numbers)*
- **AI Engineering:** *Built a hybrid RAG service (`pgvector`, BM25, RRF, cross-encoder) that raised `Recall@5` from `[X]` to `[Y]` and `MRR@5` by `[Z]%` over dense search on `[N]` held-out questions, with deterministic citation validation and LLM-as-judge faithfulness evals.*
- **Backend Engineering:** *Architected a multi-tenant FastAPI and PostgreSQL backend with `FORCE ROW LEVEL SECURITY`, Redis/`arq` async ingestion, per-tenant rate limiting, and SSE streaming; verified via `mypy --strict`, `ruff`, and Testcontainers RLS isolation tests in GitHub Actions.*

### Top 7 Interview Questions & Crisp Answers

1. **Why RRF instead of adding dense and BM25 scores?**
   Cosine similarity is bounded (`[-1, 1]`), while BM25 is unbounded (`[0, ∞)`) and shifts with corpus size and query length. Adding raw scores lets whichever scale has higher variance dominate. RRF (`1 / (60 + rank)`) uses only rank positions, needing no per-corpus calibration.
2. **Why is a cross-encoder more accurate, and why not run it on every chunk?**
   A bi-encoder embeds query and document independently, losing fine-grained token-to-token attention. A cross-encoder processes `[CLS] query [SEP] chunk [SEP]` together for full cross-attention, which is far more accurate but requires $O(N)$ forward passes per query. Running it only on the top-30 RRF candidates bounds latency while keeping high recall.
3. **How does HNSW trade recall for speed, and what does tenant filtering do to it?**
   HNSW navigates a multi-layer proximity graph in $O(\log N)$ instead of scanning all vectors; `ef_search` controls how many candidates are explored at query time. With post-filtering (RLS), `ef_search` global neighbors may belong to other tenants, starving small tenants of `k` results. `pgvector 0.8+` `hnsw.iterative_scan = 'relaxed_order'` resumes graph traversal until `k` matching rows are found.
4. **How do you know answers are faithful, and how do you check the judge?**
   Code in `citations.py` guarantees every emitted `[uuid]` came from the retrieved set, and `MIN_EVIDENCE_SCORE` refuses out-of-domain queries. Claim-level support is measured by `evals/judge.py` (`supported_claims / total_claims`). To trust the judge, you hand-label a sample (e.g., 30 answers) and verify agreement with the judge's verdicts.
5. **What happens if the worker dies halfway through a document?**
   The document stays in `processing` (or `arq` retries up to `max_tries = 3`). Because `ingest_document` deletes any prior partial chunks and inserts the new batch inside a single database transaction, retries are idempotent and never leave duplicate or half-written chunks.
6. **How would this change at 10 million chunks?**
   At 10M × 384-dim float32 vectors (~15 GB raw + HNSW graph RAM), a single Postgres node hits memory/IOPS limits. You would: (a) partition `chunks` by `tenant_id` hash/list (or move large tenants to dedicated partitions so HNSW graphs stay small and warm in RAM), (b) use half-precision (`halfvec`) or scalar/product quantization, (c) separate read replicas for query traffic, or (d) shard to a dedicated distributed vector/search tier.
7. **Why separate `tune` and `holdout` splits in the golden set?**
   Tuning chunk size, overlap, `rrf_k`, and `MIN_EVIDENCE_SCORE` on the same questions you report overfits your heuristics to those exact queries and inflates scores. Labeling by `(filename, page, answer_span)` instead of chunk UUIDs also keeps the golden set valid across chunking experiments.

---

## 4. Study & Preparation Checklist

### AI Engineering Topics Used in Verity
- **Dense Embeddings & Asymmetric Retrieval:** Bi-encoders, cosine similarity vs inner product, L2 normalization, model token limits (512 tokens for `bge-small-en-v1.5`), and why BGE uses a query-side instruction prefix.
- **Approximate Nearest Neighbor (ANN) Indexing:** HNSW graph construction (`m`, `ef_construction`), query-time `ef_search`, and filtered vector search (`pre-filtering` vs `post-filtering` vs `iterative_scan`).
- **Lexical Retrieval:** Inverted indexes, TF-IDF vs **BM25** (term frequency saturation $k_1$ and document length normalization $b$), and PostgreSQL `tsvector`/`ts_rank_cd` fallback.
- **Hybrid Fusion & Reranking:** Reciprocal Rank Fusion (`k=60`), cross-encoder architecture, logit-to-probability sigmoid normalization, and latency vs accuracy trade-offs.
- **Document Parsing & Chunking:** Token-aware recursive splitting (`tiktoken`), overlap trade-offs, preserving structural metadata (`page`, `section`), and keeping Markdown/PDF tables intact.
- **Grounded Generation & Safety:** Untrusted-data XML delimiters against indirect prompt injection, deterministic citation verification, confidence/evidence-threshold refusal, and token/cost accounting.
- **RAG Evaluation:** `Recall@k`, `MRR@k`, `Refusal Accuracy`, `Faithfulness`, `tune` vs `holdout` splits, and LLM-as-judge failure modes (position bias, JSON parsing, calibration).

### Backend Engineering Topics Used in Verity
- **PostgreSQL Multi-Tenancy:** `ENABLE` vs `FORCE ROW LEVEL SECURITY`, non-owner `NOBYPASSRLS` roles, `set_config(..., is_local=true)` with connection pooling, and `EXPLAIN ANALYZE` query-plan inspection.
- **Async Python & FastAPI:** `asyncpg` + SQLAlchemy 2.0 `AsyncSession`, `asyncio.to_thread` for CPU/disk work, `StreamingResponse` for SSE, and lifespan resource management.
- **Distributed Job Queues & Caching:** Redis + `arq` retries, SHA-256 content-addressable idempotency, Redis `MGET`/pipeline embedding cache, and sorted-set (`ZCARD` / `ZREMRANGEBYSCORE`) sliding-window rate limiting.
- **Production Operations:** Structured JSON logging (`structlog` + `contextvars`), Prometheus histograms/counters (`/metrics`), `mypy --strict`, `ruff`, and real-Postgres integration testing with `testcontainers`.
