from __future__ import annotations

import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.rls import configure_hnsw_session
from app.retrieval.types import RetrievedChunk


async def dense_search(
    session: AsyncSession,
    query_embedding: list[float],
    top_k: int,
    ef_search: int = 64,
    document_ids: list[uuid.UUID] | None = None,
) -> list[RetrievedChunk]:
    """Run cosine-similarity search via pgvector HNSW with iterative tenant scan."""
    await configure_hnsw_session(session, ef_search=ef_search)
    vector_literal = "[" + ",".join(f"{v:.8f}" for v in query_embedding) + "]"

    doc_filter = ""
    params: dict[str, object] = {"qvec": vector_literal, "top_k": top_k}
    if document_ids:
        doc_filter = "AND c.document_id = ANY(:doc_ids)"
        params["doc_ids"] = document_ids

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
            (1.0 - (c.embedding <=> CAST(:qvec AS vector))) AS score
        FROM chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE d.status = 'ready'
        {doc_filter}
        ORDER BY c.embedding <=> CAST(:qvec AS vector) ASC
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
