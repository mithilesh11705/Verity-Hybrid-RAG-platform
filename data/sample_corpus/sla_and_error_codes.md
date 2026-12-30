# Verity Platform SLA and Error Codes

<!-- page: 1 -->

## Service Level Objectives

Verity guarantees high availability for multi-tenant document question answering across production regions. All response-time SLOs are measured at the API gateway over rolling 30-day windows.

| Tier | Availability SLO | Search p99 Latency | Query TTFT p95 | Max Rate Limit |
| --- | --- | --- | --- | --- |
| Starter | 99.5% | 450 ms | 1800 ms | 60 rpm |
| Growth | 99.9% | 280 ms | 1200 ms | 300 rpm |
| Enterprise | 99.95% | 180 ms | 900 ms | 1200 rpm |

Scheduled maintenance windows occur on the first Sunday of each month between 02:00 and 04:00 UTC and are excluded from downtime calculations.

<!-- page: 2 -->

## Canonical Error Codes

Clients should handle error codes programmatically rather than matching human-readable error strings.

| Code | HTTP Status | Retryable | Meaning |
| --- | --- | --- | --- |
| ERR_AUTH_401 | 401 | No | Missing or invalid tenant API key |
| ERR_RATE_429 | 429 | Yes | Sliding-window RPM quota exceeded; inspect Retry-After |
| ERR_MEDIA_415 | 415 | No | Unsupported file extension or empty payload |
| ERR_SIZE_413 | 413 | No | File exceeds MAX_UPLOAD_MB limit (default 25 MB) |
| ERR_INGEST_502 | 502 | Yes | Transient worker failure while parsing or embedding |

When ERR_RATE_429 is returned, clients must honor the `Retry-After` response header using exponential backoff with jitter.
