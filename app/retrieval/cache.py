from __future__ import annotations

import hashlib
import json
import uuid

from redis.asyncio import Redis

from app.metrics import RETRIEVAL_CACHE_HITS_TOTAL, RETRIEVAL_CACHE_MISSES_TOTAL
from app.retrieval.types import RetrievedChunk


class RetrievalCache:
    """Tenant-scoped Redis retrieval cache with O(1) epoch-based invalidation.

    Each tenant has a monotonically increasing epoch key (`ret:epoch:{tenant_id}`).
    Document ingestion completion and deletion increment the tenant's epoch,
    immediately invalidating stale cached results without scanning Redis keys.
    """

    def __init__(self, redis: Redis | None, ttl_seconds: int = 300) -> None:
        self._redis = redis
        self._ttl_seconds = ttl_seconds

    async def _get_epoch(self, tenant_id: uuid.UUID) -> int:
        if self._redis is None:
            return 0
        raw = await self._redis.get(f"ret:epoch:{tenant_id}")
        return int(raw) if raw is not None else 0

    async def invalidate_tenant(self, tenant_id: uuid.UUID) -> None:
        """Invalidate all cached retrieval results for a single tenant in O(1)."""
        if self._redis is None:
            return
        await self._redis.incr(f"ret:epoch:{tenant_id}")

    async def _build_key(
        self,
        tenant_id: uuid.UUID,
        query: str,
        strategy: str,
        top_k: int,
        candidate_k: int,
        document_ids: list[uuid.UUID] | None,
    ) -> str:
        epoch = await self._get_epoch(tenant_id)
        doc_part = ",".join(sorted(str(d) for d in document_ids)) if document_ids else "*"
        payload = f"{strategy}:{top_k}:{candidate_k}:{doc_part}:{query}"
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"ret:v1:{tenant_id}:{epoch}:{digest}"

    async def get(
        self,
        tenant_id: uuid.UUID,
        query: str,
        strategy: str,
        top_k: int,
        candidate_k: int,
        document_ids: list[uuid.UUID] | None,
    ) -> list[RetrievedChunk] | None:
        if self._redis is None:
            return None
        key = await self._build_key(
            tenant_id=tenant_id,
            query=query,
            strategy=strategy,
            top_k=top_k,
            candidate_k=candidate_k,
            document_ids=document_ids,
        )
        raw = await self._redis.get(key)
        if raw is None:
            RETRIEVAL_CACHE_MISSES_TOTAL.labels(strategy=strategy).inc()
            return None

        RETRIEVAL_CACHE_HITS_TOTAL.labels(strategy=strategy).inc()
        rows = json.loads(raw)
        return [
            RetrievedChunk(
                chunk_id=uuid.UUID(r["chunk_id"]),
                document_id=uuid.UUID(r["document_id"]),
                filename=r["filename"],
                page=int(r["page"]),
                section=r["section"],
                chunk_type=r["chunk_type"],
                text=r["text"],
                score=float(r["score"]),
            )
            for r in rows
        ]

    async def set(
        self,
        tenant_id: uuid.UUID,
        query: str,
        strategy: str,
        top_k: int,
        candidate_k: int,
        document_ids: list[uuid.UUID] | None,
        chunks: list[RetrievedChunk],
    ) -> None:
        if self._redis is None:
            return
        key = await self._build_key(
            tenant_id=tenant_id,
            query=query,
            strategy=strategy,
            top_k=top_k,
            candidate_k=candidate_k,
            document_ids=document_ids,
        )
        serialized = json.dumps(
            [
                {
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                    "filename": c.filename,
                    "page": c.page,
                    "section": c.section,
                    "chunk_type": c.chunk_type,
                    "text": c.text,
                    "score": c.score,
                }
                for c in chunks
            ]
        )
        await self._redis.setex(key, self._ttl_seconds, serialized)
