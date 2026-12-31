from __future__ import annotations

import uuid
from typing import Any, ClassVar

from arq.connections import RedisSettings
from redis.asyncio import Redis

from app.config import get_settings
from app.db.base import create_engine, create_session_factory
from app.db.rls import set_tenant_context
from app.ingest.embedder import build_embedder
from app.ingest.pipeline import ingest_document
from app.logging import configure_logging, get_logger
from app.retrieval.cache import RetrievalCache

logger = get_logger(__name__)


async def process_document_job(
    ctx: dict[str, Any],
    document_id_str: str,
    tenant_id_str: str,
) -> int:
    """arq background job that ingests a single uploaded document under RLS."""
    document_id = uuid.UUID(document_id_str)
    tenant_id = uuid.UUID(tenant_id_str)
    session_factory = ctx["session_factory"]
    embedder = ctx["embedder"]
    settings = ctx["settings"]

    async with session_factory() as session, session.begin():
        await set_tenant_context(session, tenant_id)
        count = await ingest_document(
            session=session,
            embedder=embedder,
            settings=settings,
            document_id=document_id,
            tenant_id=tenant_id,
        )
    cache: RetrievalCache | None = ctx.get("retrieval_cache")
    if cache is not None and count > 0:
        await cache.invalidate_tenant(tenant_id)
    return count


async def startup(ctx: dict[str, Any]) -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_engine(settings)
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    ctx["settings"] = settings
    ctx["engine"] = engine
    ctx["session_factory"] = create_session_factory(engine)
    ctx["redis"] = redis
    ctx["embedder"] = build_embedder(settings, redis=redis)
    ctx["retrieval_cache"] = (
        RetrievalCache(redis=redis, ttl_seconds=settings.retrieval_cache_ttl_seconds)
        if settings.retrieval_cache_ttl_seconds > 0
        else None
    )
    logger.info("arq_worker_started", model=settings.embedding_model)


async def shutdown(ctx: dict[str, Any]) -> None:
    await ctx["redis"].aclose()
    await ctx["engine"].dispose()
    logger.info("arq_worker_stopped")


class WorkerSettings:
    functions: ClassVar[list[Any]] = [process_document_job]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(get_settings().redis_url)
    max_tries = 3
    max_jobs = 2
    retry_jobs = True
    job_timeout = 300
