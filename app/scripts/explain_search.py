from __future__ import annotations

import argparse
import asyncio
import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings
from app.db.rls import configure_hnsw_session, set_tenant_context
from app.ingest.embedder import build_embedder


async def explain(tenant_id: uuid.UUID, query: str, top_k: int) -> None:
    """Print EXPLAIN ANALYZE plans for dense HNSW and BM25/FTS queries under RLS."""
    settings = get_settings()
    engine = create_async_engine(settings.database_url, future=True)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    embedder = build_embedder(settings, redis=None)
    qvec = await embedder.embed_query(query)
    vector_literal = "[" + ",".join(f"{v:.8f}" for v in qvec) + "]"

    async with factory() as session, session.begin():
        await set_tenant_context(session, tenant_id)
        await configure_hnsw_session(session, ef_search=settings.hnsw_ef_search)

        print("=== DENSE (pgvector HNSW) ===")
        dense_plan = await session.execute(
            text(
                """
                    EXPLAIN ANALYZE
                    SELECT id, 1.0 - (embedding <=> CAST(:qvec AS vector)) AS score
                    FROM chunks
                    ORDER BY embedding <=> CAST(:qvec AS vector) ASC
                    LIMIT :top_k
                    """
            ),
            {"qvec": vector_literal, "top_k": top_k},
        )
        dense_rows: list[object] = list(dense_plan.scalars())
        for row in dense_rows:
            print(row)

        print("\n=== FTS (GIN fallback) ===")
        fts_plan = await session.execute(
            text(
                """
                    EXPLAIN ANALYZE
                    SELECT id, ts_rank_cd(tsv, plainto_tsquery('english', :query)) AS score
                    FROM chunks
                    WHERE tsv @@ plainto_tsquery('english', :query)
                    ORDER BY score DESC
                    LIMIT :top_k
                    """
            ),
            {"query": query, "top_k": top_k},
        )
        fts_rows: list[object] = list(fts_plan.scalars())
        for row in fts_rows:
            print(row)

    await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect EXPLAIN ANALYZE plans for retrieval.")
    parser.add_argument("--tenant-id", required=True, type=uuid.UUID)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    asyncio.run(explain(args.tenant_id, args.query, args.top_k))


if __name__ == "__main__":
    main()
