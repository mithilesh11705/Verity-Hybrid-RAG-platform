from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, Request, Response
from redis.asyncio import Redis

from app import __version__
from app.api.errors import register_exception_handlers
from app.api.routes import documents, health, query, search
from app.config import Settings, get_settings
from app.db.base import create_engine, create_session_factory
from app.generation.provider import build_llm_provider
from app.generation.service import GenerationService
from app.ingest.embedder import build_embedder
from app.logging import configure_logging, get_logger, request_id_var, tenant_id_var
from app.metrics import HTTP_REQUEST_DURATION_SECONDS, HTTP_REQUESTS_TOTAL
from app.retrieval.cache import RetrievalCache
from app.retrieval.rerank import build_reranker
from app.retrieval.service import RetrievalService
from app.security.rate_limit import SlidingWindowRateLimiter

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the Verity FastAPI application."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        engine = create_engine(cfg)
        redis = Redis.from_url(cfg.redis_url, decode_responses=True)
        arq_pool = None
        try:
            arq_pool = await create_pool(RedisSettings.from_dsn(cfg.redis_url))
        except Exception as exc:
            logger.warning("arq_pool_unavailable_at_startup", error=str(exc))

        app.state.engine = engine
        app.state.session_factory = create_session_factory(engine)
        app.state.redis = redis
        app.state.arq_pool = arq_pool
        app.state.rate_limiter = SlidingWindowRateLimiter(redis=redis)

        embedder = build_embedder(cfg, redis=redis)
        reranker = build_reranker(cfg)
        llm = build_llm_provider(cfg)
        retrieval_cache = (
            RetrievalCache(redis=redis, ttl_seconds=cfg.retrieval_cache_ttl_seconds)
            if cfg.retrieval_cache_ttl_seconds > 0
            else None
        )
        app.state.retrieval_cache = retrieval_cache

        retrieval_service = RetrievalService(
            embedder=embedder,
            reranker=reranker,
            settings=cfg,
            cache=retrieval_cache,
        )
        app.state.retrieval_service = retrieval_service
        app.state.generation_service = GenerationService(
            retrieval=retrieval_service,
            llm=llm,
            settings=cfg,
        )

        logger.info(
            "verity_api_started",
            env=cfg.app_env,
            embedding_model=embedder.model_name,
            reranker_model=reranker.model_name,
            llm_model=llm.model_name,
        )
        try:
            yield
        finally:
            if arq_pool is not None:
                await arq_pool.aclose()
            await redis.aclose()
            await engine.dispose()
            logger.info("verity_api_stopped")

    app = FastAPI(
        title="Verity Hybrid RAG Platform",
        version=__version__,
        description=(
            "Multi-tenant document Q&A with PostgreSQL (pgvector HNSW + pg_search BM25 + RLS), "
            "RRF fusion, cross-encoder reranking, citation-validated SSE streaming, and evals."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_and_metrics(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        req_token = request_id_var.set(req_id)
        ten_token = tenant_id_var.set("-")
        start = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = req_id
            return response
        finally:
            duration = time.perf_counter() - start
            path = request.url.path
            HTTP_REQUESTS_TOTAL.labels(
                method=request.method,
                path=path,
                status_code=str(status_code),
            ).inc()
            HTTP_REQUEST_DURATION_SECONDS.labels(
                method=request.method,
                path=path,
            ).observe(duration)
            request_id_var.reset(req_token)
            tenant_id_var.reset(ten_token)

    register_exception_handlers(app)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(query.router)
    return app


app = create_app()
