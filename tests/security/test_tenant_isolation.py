from __future__ import annotations

import os
import subprocess
import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db.models import Chunk, Document, Tenant
from app.db.rls import set_tenant_context
from app.security.auth import generate_api_key


@pytest.mark.security
@pytest.mark.integration
async def test_rls_blocks_cross_tenant_read_search_and_delete() -> None:
    """Verify Postgres RLS isolates Tenant A and Tenant B using non-owner verity_app role."""
    testcontainers_pg = pytest.importorskip("testcontainers.postgres")
    PostgresContainer = testcontainers_pg.PostgresContainer

    with PostgresContainer("pgvector/pgvector:pg16") as pg:
        sync_url = pg.get_connection_url()
        admin_url = sync_url.replace("psycopg2", "asyncpg").replace(
            "postgresql://", "postgresql+asyncpg://"
        )
        env = os.environ.copy()
        env["DATABASE_ADMIN_URL"] = admin_url
        env["DATABASE_URL"] = admin_url
        env["APP_DB_PASSWORD"] = "test_app_pw"
        subprocess.run(["alembic", "upgrade", "head"], check=True, env=env)

        app_url = admin_url.replace(
            f"{pg.username}:{pg.password}@",
            "verity_app:test_app_pw@",
        )

        admin_engine = create_async_engine(admin_url, future=True)
        app_engine = create_async_engine(app_url, future=True)
        admin_factory = async_sessionmaker(admin_engine, class_=AsyncSession, expire_on_commit=False)
        app_factory = async_sessionmaker(app_engine, class_=AsyncSession, expire_on_commit=False)

        try:
            _, hash_a = generate_api_key()
            _, hash_b = generate_api_key()
            tenant_a = uuid.uuid4()
            tenant_b = uuid.uuid4()
            doc_b = uuid.uuid4()

            async with admin_factory() as session:
                async with session.begin():
                    session.add_all(
                        [
                            Tenant(id=tenant_a, name="Tenant A", api_key_hash=hash_a),
                            Tenant(id=tenant_b, name="Tenant B", api_key_hash=hash_b),
                        ]
                    )
                    await session.flush()
                    session.add(
                        Document(
                            id=doc_b,
                            tenant_id=tenant_b,
                            filename="secret_b.md",
                            content_type="text/markdown",
                            sha256="b" * 64,
                            status="ready",
                            page_count=1,
                            chunk_count=1,
                        )
                    )
                    await session.flush()
                    session.add(
                        Chunk(
                            tenant_id=tenant_b,
                            document_id=doc_b,
                            ordinal=0,
                            text="Tenant B confidential revenue forecast.",
                            page=1,
                            section="Confidential",
                            chunk_type="text",
                            strategy="recursive_384_48",
                            token_count=5,
                            embedding=[0.01] * 384,
                        )
                    )

            # Tenant A attempts to read, search, and delete Tenant B's data as verity_app
            async with app_factory() as session:
                async with session.begin():
                    await set_tenant_context(session, tenant_a)
                    docs = (await session.execute(select(Document))).scalars().all()
                    chunks = (await session.execute(select(Chunk))).scalars().all()
                    assert docs == []
                    assert chunks == []

                    deleted = await session.execute(
                        text("DELETE FROM documents WHERE id = :doc_id"),
                        {"doc_id": str(doc_b)},
                    )
                    assert deleted.rowcount == 0

            # Tenant B still sees its own document
            async with app_factory() as session:
                async with session.begin():
                    await set_tenant_context(session, tenant_b)
                    docs_b = (await session.execute(select(Document))).scalars().all()
                    assert len(docs_b) == 1
                    assert docs_b[0].id == doc_b
        finally:
            await app_engine.dispose()
            await admin_engine.dispose()
