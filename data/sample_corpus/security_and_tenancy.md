# Security and Multi-Tenancy Specification

<!-- page: 1 -->

## Database Row-Level Security

Every tenant-owned table (`documents`, `chunks`, `query_logs`) enforces PostgreSQL Row-Level Security with `FORCE ROW LEVEL SECURITY` enabled. Runtime API and worker processes connect as the non-owner `verity_app` database role, which holds `NOSUPERUSER` and `NOBYPASSRLS` attributes.

Before any query executes inside a transaction, the application executes a parameterized `set_config('app.current_tenant_id', :tid, true)` call. Because `is_local` is set to `true`, the tenant binding automatically clears when the transaction commits or rolls back, preventing cross-tenant leakage across pooled connections.

## API Key Storage and Verification

API keys use the `vrty_` prefix followed by 32 bytes of URL-safe cryptographic randomness. Only the SHA-256 hex digest is persisted in `tenants.api_key_hash`. Incoming credentials are compared using constant-time `hmac.compare_digest` to mitigate timing side-channel attacks.

<!-- page: 2 -->

## Prompt Injection Defense and Citation Integrity

Retrieved document text is always treated as untrusted data and enclosed inside `<context>` and `<source>` XML delimiters. System instructions explicitly forbid following directives embedded in uploaded files.

After streaming finishes, a deterministic Python validator checks every bracketed UUID citation against the exact set of chunk IDs returned by retrieval. Any hallucinated or unretrieved chunk ID is stripped before the terminal `done` event is emitted. Claim-level semantic support is evaluated separately by the faithfulness judge.
