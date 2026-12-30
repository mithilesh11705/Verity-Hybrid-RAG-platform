from __future__ import annotations

import uuid

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


async def set_tenant_context(session: AsyncSession, tenant_id: uuid.UUID) -> None:
    """Bind the current PostgreSQL transaction to a single tenant for RLS.

    Uses `set_config(..., is_local => true)`, equivalent to `SET LOCAL` but safely
    parameterized so no string interpolation is ever executed.
    """
    await session.execute(
        text("SELECT set_config('app.current_tenant_id', :tid, true)"),
        {"tid": str(tenant_id)},
    )


async def configure_hnsw_session(session: AsyncSession, ef_search: int = 64) -> None:
    """Enable pgvector iterative index scan so tenant filters do not starve top-k."""
    bounded = max(10, min(int(ef_search), 500))
    await session.execute(text(f"SET LOCAL hnsw.ef_search = {bounded}"))
    await session.execute(text("SET LOCAL hnsw.iterative_scan = 'relaxed_order'"))
