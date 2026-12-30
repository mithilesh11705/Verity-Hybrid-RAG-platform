from __future__ import annotations

import re
import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.retrieval.types import RetrievedChunk

_HAS_PG_SEARCH_SQL = text(
    """
    SELECT EXISTS (
        SELECT 1 FROM pg_indexes
        WHERE schemaname = 'public' AND indexname = 'ix_chunks_bm25'
    )
    """
)


async def _has_bm25_index(session: AsyncSession) -> bool:
    result = await session.execute(_HAS_PG_SEARCH_SQL)
    return bool(result.scalar())


_SAFE_TERM_RE = re.compile(r"[A-Za-z0-9_]+")


def _sanitize_paradedb_query(query: str) -> str:
    """Convert arbitrary natural-language input into safe Tantivy query terms."""
    terms = [t.lower() for t in _SAFE_TERM_RE.findall(query)]
    return " ".join(terms)


async def bm25_search(
    session: AsyncSession,
    query: str,
    top_k: int,
    document_ids: list[uuid.UUID] | None = None,
) -> list[RetrievedChunk]:
    """Search using ParadeDB pg_search BM25, falling back to Postgres FTS if unavailable."""
    use_bm25 = await _has_bm25_index(session)
    doc_filter = ""
    safe_query = _sanitize_paradedb_query(query) if use_bm25 else query
    if not safe_query:
        return []
    params: dict[str, object] = {"query": safe_query, "top_k": top_k}
    if document_ids:
        doc_filter = "AND c.document_id = ANY(:doc_ids)"
        params["doc_ids"] = document_ids

    if use_bm25:
        sql = text(
            f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.page,
                c.section,
                c.chunk_type,
                c.text,
                paradedb.score(c.id) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'ready'
              AND c.id @@@ paradedb.parse(:query)
              {doc_filter}
            ORDER BY score DESC
            LIMIT :top_k
            """
        )
    else:
        sql = text(
            f"""
            SELECT
                c.id AS chunk_id,
                c.document_id,
                d.filename,
                c.page,
                c.section,
                c.chunk_type,
                c.text,
                ts_rank_cd(c.tsv, plainto_tsquery('english', :query)) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE d.status = 'ready'
              AND c.tsv @@ plainto_tsquery('english', :query)
              {doc_filter}
            ORDER BY score DESC
            LIMIT :top_k
            """
        )

    rows = (await session.execute(sql, params)).mappings().all()
    return [
        RetrievedChunk(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            filename=row["filename"],
            page=int(row["page"]),
            section=row["section"],
            chunk_type=row["chunk_type"],
            text=row["text"],
            score=float(row["score"]),
        )
        for row in rows
    ]
