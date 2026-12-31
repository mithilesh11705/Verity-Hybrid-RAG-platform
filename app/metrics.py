from __future__ import annotations

from prometheus_client import Counter, Histogram

HTTP_REQUESTS_TOTAL = Counter(
    "verity_http_requests_total",
    "Total HTTP requests handled by Verity API",
    ["method", "path", "status_code"],
)

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "verity_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

RETRIEVAL_STAGE_DURATION_MS = Histogram(
    "verity_retrieval_stage_duration_ms",
    "Latency of each retrieval stage in milliseconds",
    ["stage"],
    buckets=(1, 5, 10, 25, 50, 100, 200, 500, 1000, 2500),
)

INGEST_JOBS_TOTAL = Counter(
    "verity_ingest_jobs_total",
    "Document ingestion jobs grouped by outcome",
    ["status"],
)

LLM_TOKENS_TOTAL = Counter(
    "verity_llm_tokens_total",
    "LLM tokens consumed",
    ["direction", "model"],
)

LLM_COST_USD_TOTAL = Counter(
    "verity_llm_cost_usd_total",
    "Estimated LLM cost in USD",
    ["model"],
)

RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "verity_rate_limit_rejections_total",
    "Total requests rejected by per-tenant rate limiter",
)

RETRIEVAL_CACHE_HITS_TOTAL = Counter(
    "verity_retrieval_cache_hits_total",
    "Total retrieval cache hits in Redis",
    ["strategy"],
)

RETRIEVAL_CACHE_MISSES_TOTAL = Counter(
    "verity_retrieval_cache_misses_total",
    "Total retrieval cache misses in Redis",
    ["strategy"],
)
