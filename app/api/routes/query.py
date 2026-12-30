from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import AuthenticatedTenant, authenticate_tenant, get_tenant_db_session
from app.api.schemas import QueryRequest
from app.generation.service import GenerationService

router = APIRouter(prefix="/v1/query", tags=["query"])


@router.post("")
async def query_with_citations(
    payload: QueryRequest,
    request: Request,
    tenant: AuthenticatedTenant = Depends(authenticate_tenant),
    session: AsyncSession = Depends(get_tenant_db_session),
) -> StreamingResponse:
    """Stream a grounded, citation-validated answer over Server-Sent Events (SSE)."""
    generation: GenerationService = request.app.state.generation_service
    event_stream = generation.stream_answer(
        session=session,
        tenant_id=tenant.id,
        payload=payload,
    )
    return StreamingResponse(
        event_stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
