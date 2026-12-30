# Data Retention, Privacy, and Compliance Policy

<!-- page: 1 -->

## Tenant Data Lifecycle

Uploaded raw files are stored under `STORAGE_DIR/<tenant_id>/<document_id>.<ext>`. When a tenant calls `DELETE /v1/documents/{id}`, Verity deletes the PostgreSQL `documents` row (cascading to `chunks`), and removes the raw file from disk in a non-blocking worker thread.

Query audit logs (`query_logs`) are retained for 90 days by default to support cost attribution and faithfulness audits.

<!-- page: 2 -->

## Subprocessor and Model Data Handling

| Provider Mode | Prompt Retention | Zero-Data-Retention (ZDR) | Recommended Use |
| --- | --- | --- | --- |
| OpenRouter `:free` | Provider-dependent | No | Public demos, testing, non-sensitive corpora |
| OpenRouter Paid ZDR | 0 days | Yes | Production PII / confidential enterprise docs |
| Local Ollama / vLLM | 0 days (on-prem) | Yes | Air-gapped or strict HIPAA/SOC2 workloads |

Tenants handling regulated PII must not route queries through `:free` endpoints.
