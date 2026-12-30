# Incident Postmortem: INC-2026-041 (HNSW Recall Drop)

<!-- page: 1 -->

## Summary and Impact

On April 14, 2026, enterprise tenants with fewer than 5% of total corpus rows experienced a 34% drop in `Recall@5` for dense vector queries between 09:12 and 10:05 UTC. BM25 and RRF hybrid queries remained partially degraded because dense candidates returned fewer than `top_k` rows.

## Root Cause

PostgreSQL's HNSW index (`ef_search = 64`) traversed the top 64 nearest neighbors globally before applying the Row-Level Security `tenant_id` predicate. For small tenants, fewer than 5 of those 64 global neighbors belonged to the authenticated tenant, causing under-filled result sets.

<!-- page: 2 -->

## Remediation and Action Items

Enabling `SET LOCAL hnsw.iterative_scan = 'relaxed_order'` (available in `pgvector >= 0.8`) allows the index scan to continue traversing the HNSW graph until `LIMIT k` matching tenant rows are collected.

| Action ID | Owner | Change | Status |
| --- | --- | --- | --- |
| AI-4101 | Storage Team | Enable `hnsw.iterative_scan = 'relaxed_order'` per transaction | Completed |
| AI-4102 | QA | Add small-tenant vs large-tenant recall regression test | Completed |
| AI-4103 | SRE | Alert when dense query returns `< top_k` on corpora `> 1000` chunks | Completed |
