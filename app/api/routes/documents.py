from __future__ import annotations

import asyncio
import hashlib
import uuid
from pathlib import Path
from typing import cast

from arq import ArqRedis
from fastapi import APIRouter, Depends, File, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedTenant, authenticate_tenant, get_tenant_db_session
from app.api.errors import NotFoundError, PayloadTooLargeError, UnsupportedMediaError
from app.api.schemas import DocumentResponse, DocumentStatus, DocumentUploadResponse
from app.config import Settings
from app.db.models import Document
from app.ingest.parsers import SUPPORTED_EXTENSIONS
from app.retrieval.cache import RetrievalCache

router = APIRouter(prefix="/v1/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    tenant: AuthenticatedTenant = Depends(authenticate_tenant),
    session: AsyncSession = Depends(get_tenant_db_session),
) -> DocumentUploadResponse:
    """Validate upload, deduplicate by (tenant_id, sha256), and enqueue ingestion job."""
    settings: Settings = request.app.state.settings
    filename = Path(file.filename or "upload.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedMediaError(
            f"Unsupported file type '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    data = await file.read()
    if not data:
        raise UnsupportedMediaError("Uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"File exceeds maximum allowed size of {settings.max_upload_mb} MB."
        )

    sha256 = hashlib.sha256(data).hexdigest()

    existing = (
        await session.execute(
            select(Document).where(
                Document.tenant_id == tenant.id,
                Document.sha256 == sha256,
            )
        )
    ).scalar_one_or_none()
    if existing is not None:
        return DocumentUploadResponse(
            document_id=existing.id,
            job_id=None,
            filename=existing.filename,
            status=cast(DocumentStatus, existing.status),
            duplicate=True,
        )

    doc_id = uuid.uuid4()
    tenant_dir = settings.storage_dir / str(tenant.id)
    tenant_dir.mkdir(parents=True, exist_ok=True)
    storage_path = tenant_dir / f"{doc_id}{suffix}"
    storage_path.write_bytes(data)

    doc = Document(
        id=doc_id,
        tenant_id=tenant.id,
        filename=filename,
        content_type=file.content_type or "application/octet-stream",
        sha256=sha256,
        status="pending",
        storage_path=str(storage_path),
    )
    session.add(doc)
    await session.flush()

    job_id: str | None = None
    arq_pool: ArqRedis | None = getattr(request.app.state, "arq_pool", None)
    if arq_pool is not None:
        job = await arq_pool.enqueue_job(
            "process_document_job",
            str(doc.id),
            str(tenant.id),
        )
        job_id = job.job_id if job is not None else None

    return DocumentUploadResponse(
        document_id=doc.id,
        job_id=job_id,
        filename=doc.filename,
        status="pending",
        duplicate=False,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    session: AsyncSession = Depends(get_tenant_db_session),
) -> DocumentResponse:
    """Fetch document ingestion status and metadata (RLS-scoped)."""
    doc = (
        await session.execute(select(Document).where(Document.id == document_id))
    ).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found.")
    return DocumentResponse.model_validate(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    request: Request,
    tenant: AuthenticatedTenant = Depends(authenticate_tenant),
    session: AsyncSession = Depends(get_tenant_db_session),
) -> None:
    """Delete a document, cascade its chunks, and remove the stored source file."""
    doc = (
        await session.execute(select(Document).where(Document.id == document_id))
    ).scalar_one_or_none()
    if doc is None:
        raise NotFoundError(f"Document {document_id} not found.")

    storage_path = doc.storage_path
    await session.delete(doc)
    await session.flush()

    cache: RetrievalCache | None = getattr(request.app.state, "retrieval_cache", None)
    if cache is not None:
        await cache.invalidate_tenant(tenant.id)

    if storage_path:
        await asyncio.to_thread(_delete_stored_file, storage_path)


def _delete_stored_file(storage_path: str) -> None:
    path = Path(storage_path)
    if path.exists():
        path.unlink(missing_ok=True)
