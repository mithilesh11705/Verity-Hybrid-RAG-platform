# Verity REST API Reference (v1)

<!-- page: 1 -->

## Authentication and Headers

All `/v1/*` endpoints require a tenant API key passed via either `X-API-Key: vrty_...` or `Authorization: Bearer vrty_...`. Every response includes `X-Request-ID` for log correlation.

## Endpoints Overview

| Method | Path | Success Code | Description |
| --- | --- | --- | --- |
| POST | `/v1/documents` | 202 | Upload document; deduplicates by `(tenant_id, sha256)` |
| GET | `/v1/documents/{id}` | 200 | Retrieve document status (`pending`, `processing`, `ready`, `failed`) |
| DELETE | `/v1/documents/{id}` | 204 | Delete document, cascade chunks, remove stored file |
| POST | `/v1/search` | 200 | Execute `dense`, `bm25`, `hybrid`, or `hybrid_rerank` search |
| POST | `/v1/query` | 200 | Stream cited answer over `text/event-stream` (SSE) |

<!-- page: 2 -->

## Server-Sent Events (SSE) Contract

`POST /v1/query` emits four event types in order:
1. `event: sources` — retrieved chunks and per-stage retrieval latencies (`embed_ms`, `dense_ms`, `bm25_ms`, `fusion_ms`, `rerank_ms`).
2. `event: token` — incremental answer text deltas (`{"text": "..."}`).
3. `event: done` — terminal payload with `model`, `refused` boolean, validated `citations`, `rejected_citation_ids`, and token `usage`.
4. `event: error` — emitted only if upstream LLM streaming fails mid-flight.
