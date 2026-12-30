# Document Ingestion Operations Guide

<!-- page: 1 -->

## Asynchronous Queue and Idempotency

Uploading a file via `POST /v1/documents` computes its SHA-256 digest and checks for an existing row matching `(tenant_id, sha256)`. Duplicate uploads return `202 Accepted` with `duplicate: true` and do not enqueue a second worker job.

New documents are enqueued on Redis using `arq` (`WorkerSettings.max_tries = 3`, `job_timeout = 300`). The background worker parses the file, chunks text recursively by token count, generates batched embeddings, and deletes any prior partial chunks before inserting the new batch inside a single database transaction.

## Supported Formats

| Format | Extension | Parser | Page Metadata |
| --- | --- | --- | --- |
| PDF | .pdf | PyMuPDF + pdfplumber (tables) | Exact page number |
| Word | .docx | python-docx | Single-page with headings |
| Markdown | .md | Custom heading/table parser | Supports `<!-- page: N -->` markers |
| Plain Text | .txt | Custom heading/table parser | Supports `<!-- page: N -->` markers |

If parsing or embedding fails after retries, the document row transitions to `status = 'failed'` with the truncated exception stored in `documents.error`.
