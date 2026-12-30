from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import Depends, Header, Request
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import UnauthorizedError
from app.db.models import Tenant
from app.db.rls import set_tenant_context
from app.logging import tenant_id_var
from app.security.auth import hash_api_key
from app.security.rate_limit import SlidingWindowRateLimiter


@dataclass(frozen=True)
class AuthenticatedTenant:
    id: uuid.UUID
    name: str
    rate_limit_rpm: int


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield an async DB session inside a request lifecycle."""
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session


def get_redis(request: Request) -> Redis:
    """Return the shared async Redis client."""
    redis: Redis = request.app.state.redis
    return redis


async def authenticate_tenant(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    session: AsyncSession = Depends(get_db_session),
) -> AuthenticatedTenant:
    """Authenticate tenant via X-API-Key or Bearer token and enforce rate limit."""
    raw_key = x_api_key
    if not raw_key and authorization and authorization.lower().startswith("bearer "):
        raw_key = authorization[7:].strip()

    if not raw_key:
        raise UnauthorizedError("Missing X-API-Key or Authorization Bearer header.")

    key_hash = hash_api_key(raw_key)
    stmt = select(Tenant).where(Tenant.api_key_hash == key_hash)
    result = await session.execute(stmt)
    tenant = result.scalar_one_or_none()
    if tenant is None:
        raise UnauthorizedError("Invalid API key.")

    tenant_id_var.set(str(tenant.id))

    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is not None:
        await limiter.check(tenant.id, tenant.rate_limit_rpm)

    return AuthenticatedTenant(
        id=tenant.id,
        name=tenant.name,
        rate_limit_rpm=tenant.rate_limit_rpm,
    )


async def get_tenant_db_session(
    request: Request,
    tenant: AuthenticatedTenant = Depends(authenticate_tenant),
) -> AsyncIterator[AsyncSession]:
    """Yield a DB session strictly bound to the authenticated tenant via RLS."""
    session_factory = request.app.state.session_factory
    async with session_factory() as session, session.begin():
        await set_tenant_context(session, tenant.id)
        yield session
