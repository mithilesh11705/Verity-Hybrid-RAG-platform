# Embedding Cache and Rate Limiting Design

<!-- page: 1 -->

## Redis Embedding Cache

To avoid recomputing identical embeddings across repeated queries and re-ingested boilerplate paragraphs, `CachedEmbedder` stores 384-dimensional float vectors in Redis keyed by `emb:{model_name}:{kind}:{sha256(text)}`.

The default TTL is `604800` seconds (7 days). Cache hits bypass `sentence-transformers` inference completely, reducing `embed_ms` from ~18 ms to under 1 ms on CPU.

<!-- page: 2 -->

## Sliding-Window Rate Limiter

Per-tenant rate limiting uses a Redis sorted set (`rl:tenant:{tenant_id}`) scored by Unix millisecond timestamps. On each authenticated request:
1. Entries older than 60 seconds are pruned via `ZREMRANGEBYSCORE`.
2. Current cardinality is checked with `ZCARD` against `tenants.rate_limit_rpm`.
3. If `current_count >= limit`, the request is rejected with HTTP `429`, `Retry-After: 60`, and `verity_rate_limit_rejections_total` is incremented.
