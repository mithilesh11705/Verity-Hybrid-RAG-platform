from __future__ import annotations

import asyncio
import uuid
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Chunk, Document
from app.ingest.chunkers import chunk_elements
from app.ingest.embedder import Embedder
from app.ingest.parsers import parse_document
from app.logging import get_logger
from app.metrics import INGEST_JOBS_TOTAL

logger = get_logger(__name__)


async def ingest_document(
    session: AsyncSession,
    embedder: Embedder,
    settings: Settings,
    document_id: uuid.UUID,
    tenant_id: uuid.UUID,
) -> int:
    """Parse, chunk, embed, and atomically replace chunks for a document.

    Designed to be idempotent: re-running after a worker crash deletes any partial
    chunks for `document_id` before inserting the fresh batch inside one transaction.
    """
    stmt = select(Document).where(
        Document.id == document_id,
        Document.tenant_id == tenant_id,
    )
    doc = (await session.execute(stmt)).scalar_one_or_none()
    if doc is None:
        logger.warning("ingest_document_missing", document_id=str(document_id))
        return 0

    if not doc.storage_path:
        doc.status = "failed"
        doc.error = "Document storage_path is missing."
        INGEST_JOBS_TOTAL.labels(status="failed").inc()
        return 0

    path = Path(doc.storage_path)
    exists = await asyncio.to_thread(path.exists)
    if not exists:
        doc.status = "failed"
        doc.error = f"Source file not found: {path.name}"
        INGEST_JOBS_TOTAL.labels(status="failed").inc()
        return 0

    doc.status = "processing"
    doc.error = None
    await session.flush()

    try:
        elements, page_count = await asyncio.to_thread(parse_document, path)
        drafts = chunk_elements(
            elements,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        )
        if not drafts:
            raise ValueError("No extractable text found in document.")

        embeddings = await embedder.embed_documents([d.text for d in drafts])

        # Idempotent replace: clear any prior partial chunks before inserting.
        await session.execute(
            delete(Chunk).where(
                Chunk.document_id == doc.id,
                Chunk.tenant_id == tenant_id,
            )
        )

        chunk_rows = [
            Chunk(
                tenant_id=tenant_id,
                document_id=doc.id,
                ordinal=draft.ordinal,
                text=draft.text,
                page=draft.page,
                section=draft.section,
                chunk_type=draft.chunk_type,
                strategy=draft.strategy,
                token_count=draft.token_count,
                embedding=vector,
            )
            for draft, vector in zip(drafts, embeddings, strict=True)
        ]
        session.add_all(chunk_rows)

        doc.status = "ready"
        doc.page_count = page_count
        doc.chunk_count = len(chunk_rows)
        doc.error = None
        await session.flush()

        INGEST_JOBS_TOTAL.labels(status="ready").inc()
        logger.info(
            "ingest_document_completed",
            document_id=str(doc.id),
            page_count=page_count,
            chunk_count=len(chunk_rows),
        )
        return len(chunk_rows)
    except Exception as exc:
        doc.status = "failed"
        doc.error = str(exc)[:2000]
        await session.flush()
        INGEST_JOBS_TOTAL.labels(status="failed").inc()
        logger.exception("ingest_document_failed", document_id=str(doc.id), error=str(exc))
        raise
