# Kubernetes and Production Deployment Guide

<!-- page: 1 -->

## Container Topology

Verity deploys as two stateless workloads (`verity-api` and `verity-worker`) backed by managed PostgreSQL 16 (ParadeDB) and Redis 7. Database migrations run as a pre-deploy Kubernetes `Job` using `DATABASE_ADMIN_URL`, while runtime pods connect via `DATABASE_URL` as `verity_app`.

## Resource Sizing

| Component | CPU Request | Memory Request | Replicas (Min/Max) | Notes |
| --- | --- | --- | --- | --- |
| `verity-api` | 500m | 1 Gi | 2 / 8 | Scales on HTTP request latency |
| `verity-worker` | 1000m | 2 Gi | 2 / 6 | Loads BGE-small weights into RAM |
| `redis` | 250m | 512 Mi | 1 | Persistence via AOF enabled |

<!-- page: 2 -->

## Health Probes and Graceful Shutdown

Kubernetes liveness probes target `GET /healthz` every 10 seconds, while readiness probes target `GET /readyz` (which executes `SELECT 1` on Postgres and `PING` on Redis).

During rolling updates, `verity-worker` sets `terminationGracePeriodSeconds: 330` so in-flight `arq` jobs (which have `job_timeout = 300`) finish cleanly before `SIGKILL`.
