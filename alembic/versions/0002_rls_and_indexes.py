"""Enable RLS, non-owner app role, and ParadeDB pg_search BM25 index (with FTS fallback).

Revision ID: 0002_rls_and_indexes
Revises: 0001_initial_schema
Create Date: 2026-12-30
"""

from __future__ import annotations

import os
from collections.abc import Sequence

from alembic import op

revision: str = "0002_rls_and_indexes"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Enable ParadeDB pg_search BM25 index when extension is available; FTS GIN index remains as fallback.
    op.execute(
        """
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'pg_search') THEN
                CREATE EXTENSION IF NOT EXISTS pg_search;
                EXECUTE 'CREATE INDEX IF NOT EXISTS ix_chunks_bm25 ON chunks USING bm25 (id, tenant_id, document_id, section, text) WITH (key_field = ''id'')';
            END IF;
        END
        $$;
        """
    )

    # Create non-owner, NOBYPASSRLS application role so Postgres ALWAYS enforces RLS.
    app_password = os.getenv("APP_DB_PASSWORD", "verity_app_dev").replace("'", "''")
    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'verity_app') THEN
                CREATE ROLE verity_app LOGIN PASSWORD '{app_password}' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
            END IF;
        END
        $$;
        """
    )

    op.execute("GRANT USAGE ON SCHEMA public TO verity_app")
    op.execute("GRANT SELECT ON TABLE tenants TO verity_app")
    op.execute("GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE documents, chunks, query_logs TO verity_app")
    op.execute("GRANT SELECT, INSERT ON TABLE eval_runs TO verity_app")

    # Enforce row-level security on every tenant-owned table.
    tenant_tables = ("documents", "chunks", "query_logs")
    for table in tenant_tables:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table}")
        op.execute(
            f"""
            CREATE POLICY {table}_tenant_isolation ON {table}
                USING (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid)
                WITH CHECK (tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')::uuid)
            """
        )


def downgrade() -> None:
    for table in ("query_logs", "chunks", "documents"):
        op.execute(f"DROP POLICY IF EXISTS {table}_tenant_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")

    op.execute("DROP INDEX IF EXISTS ix_chunks_bm25")
    op.execute("REVOKE ALL PRIVILEGES ON TABLE tenants, documents, chunks, query_logs, eval_runs FROM verity_app")
    op.execute("REVOKE USAGE ON SCHEMA public FROM verity_app")
