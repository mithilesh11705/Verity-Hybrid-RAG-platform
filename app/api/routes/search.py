from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedTenant, authenticate_tenant, get_tenant_db_session
from app.api.schemas import SearchRequest, SearchResponse, SearchResultItem
from app.retrieval.service import RetrievalService

router = APIRouter(prefix="/v1/search", tags=["search"])


@router.post("", response_model=SearchResponse)
async def search_documents(
    payload: SearchRequest,
    request: Request,
    tenant: AuthenticatedTenant = Depends(authenticate_tenant),
    session: AsyncSession = Depends(get_tenant_db_session),
) -> SearchResponse:
    """Execute dense, BM25, RRF hybrid, or hybrid+rerank search under tenant RLS."""
    retrieval: RetrievalService = request.app.state.retrieval_service
    outcome = await retrieval.search(
        session=session,
        query=payload.query,
        top_k=payload.top_k,
        strategy=payload.strategy,
        document_ids=payload.document_ids,
        tenant_id=tenant.id,
    )
    items = [
        SearchResultItem(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page=chunk.page,
            section=chunk.section,
            chunk_type=chunk.chunk_type,
            text=chunk.text,
            score=round(chunk.score, 6),
            rank=rank,
        )
        for rank, chunk in enumerate(outcome.chunks, start=1)
    ]
    return SearchResponse(
        query=payload.query,
        strategy=payload.strategy,
        results=items,
        stage_latencies_ms=outcome.stage_latencies_ms,
    )
