from __future__ import annotations

import time
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import RetrievalStrategy
from app.config import Settings
from app.ingest.embedder import Embedder
from app.metrics import RETRIEVAL_STAGE_DURATION_MS
from app.retrieval.bm25 import bm25_search
from app.retrieval.cache import RetrievalCache
from app.retrieval.dense import dense_search
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.rerank import Reranker
from app.retrieval.types import RetrievedChunk


class RetrievalOutcome:
    def __init__(
        self,
        chunks: list[RetrievedChunk],
        stage_latencies_ms: dict[str, float],
    ) -> None:
        self.chunks = chunks
        self.stage_latencies_ms = stage_latencies_ms


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


class RetrievalService:
    """Coordinates dense, BM25, RRF hybrid fusion, cross-encoder reranking, and caching."""

    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker,
        settings: Settings,
        cache: RetrievalCache | None = None,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._settings = settings
        self._cache = cache

    async def search(
        self,
        session: AsyncSession,
        query: str,
        top_k: int = 5,
        strategy: RetrievalStrategy = "hybrid_rerank",
        document_ids: list[uuid.UUID] | None = None,
        tenant_id: uuid.UUID | None = None,
    ) -> RetrievalOutcome:
        total_start = time.perf_counter()
        candidate_k = max(top_k, self._settings.rerank_candidate_k)

        if self._cache is not None and tenant_id is not None:
            cached = await self._cache.get(
                tenant_id=tenant_id,
                query=query,
                strategy=strategy,
                top_k=top_k,
                candidate_k=candidate_k,
                document_ids=document_ids,
            )
            if cached is not None:
                return RetrievalOutcome(
                    chunks=cached,
                    stage_latencies_ms={
                        "cache_hit": 1.0,
                        "total_ms": _elapsed_ms(total_start),
                    },
                )

        chunks, timings = await self._search_uncached(
            session=session,
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            strategy=strategy,
            document_ids=document_ids,
        )
        timings["total_ms"] = _elapsed_ms(total_start)

        if self._cache is not None and tenant_id is not None:
            await self._cache.set(
                tenant_id=tenant_id,
                query=query,
                strategy=strategy,
                top_k=top_k,
                candidate_k=candidate_k,
                document_ids=document_ids,
                chunks=chunks,
            )

        return RetrievalOutcome(chunks=chunks, stage_latencies_ms=timings)

    async def _search_uncached(
        self,
        session: AsyncSession,
        query: str,
        top_k: int,
        candidate_k: int,
        strategy: RetrievalStrategy,
        document_ids: list[uuid.UUID] | None,
    ) -> tuple[list[RetrievedChunk], dict[str, float]]:
        timings: dict[str, float] = {}

        if strategy == "dense":
            t0 = time.perf_counter()
            qvec = await self._embedder.embed_query(query)
            timings["embed_ms"] = _elapsed_ms(t0)
            RETRIEVAL_STAGE_DURATION_MS.labels(stage="embed").observe(timings["embed_ms"])

            t0 = time.perf_counter()
            chunks = await dense_search(
                session=session,
                query_embedding=qvec,
                top_k=top_k,
                ef_search=self._settings.hnsw_ef_search,
                document_ids=document_ids,
            )
            timings["dense_ms"] = _elapsed_ms(t0)
            RETRIEVAL_STAGE_DURATION_MS.labels(stage="dense").observe(timings["dense_ms"])
            return chunks, timings

        if strategy == "bm25":
            t0 = time.perf_counter()
            chunks = await bm25_search(
                session=session,
                query=query,
                top_k=top_k,
                document_ids=document_ids,
            )
            timings["bm25_ms"] = _elapsed_ms(t0)
            RETRIEVAL_STAGE_DURATION_MS.labels(stage="bm25").observe(timings["bm25_ms"])
            return chunks, timings

        t0 = time.perf_counter()
        qvec = await self._embedder.embed_query(query)
        timings["embed_ms"] = _elapsed_ms(t0)
        RETRIEVAL_STAGE_DURATION_MS.labels(stage="embed").observe(timings["embed_ms"])

        t0 = time.perf_counter()
        dense_hits = await dense_search(
            session=session,
            query_embedding=qvec,
            top_k=candidate_k,
            ef_search=self._settings.hnsw_ef_search,
            document_ids=document_ids,
        )
        timings["dense_ms"] = _elapsed_ms(t0)
        RETRIEVAL_STAGE_DURATION_MS.labels(stage="dense").observe(timings["dense_ms"])

        t0 = time.perf_counter()
        bm25_hits = await bm25_search(
            session=session,
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
        )
        timings["bm25_ms"] = _elapsed_ms(t0)
        RETRIEVAL_STAGE_DURATION_MS.labels(stage="bm25").observe(timings["bm25_ms"])

        t0 = time.perf_counter()
        fused = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            rrf_k=self._settings.rrf_k,
            top_k=candidate_k if strategy == "hybrid_rerank" else top_k,
        )
        timings["fusion_ms"] = _elapsed_ms(t0)
        RETRIEVAL_STAGE_DURATION_MS.labels(stage="fusion").observe(timings["fusion_ms"])

        if strategy == "hybrid":
            return fused, timings

        t0 = time.perf_counter()
        reranked = await self._reranker.rerank(query=query, candidates=fused, top_k=top_k)
        timings["rerank_ms"] = _elapsed_ms(t0)
        RETRIEVAL_STAGE_DURATION_MS.labels(stage="rerank").observe(timings["rerank_ms"])
        return reranked, timings
