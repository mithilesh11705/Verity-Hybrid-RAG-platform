from __future__ import annotations

import asyncio
import uuid

from app.retrieval.cache import RetrievalCache
from app.retrieval.types import RetrievedChunk


class _FakeRedis:
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def setex(self, key: str, _ttl: int, value: str) -> None:
        self._store[key] = value

    async def incr(self, key: str) -> int:
        val = int(self._store.get(key, "0")) + 1
        self._store[key] = str(val)
        return val


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="sla.md",
        page=1,
        section="SLOs",
        chunk_type="table",
        text="Enterprise p99 = 180 ms",
        score=0.99,
    )


def test_retrieval_cache_tenant_isolation_and_invalidation() -> None:
    async def _run() -> None:
        redis = _FakeRedis()
        cache = RetrievalCache(redis=redis, ttl_seconds=300)  # type: ignore[arg-type]
        tenant_a = uuid.uuid4()
        tenant_b = uuid.uuid4()
        chunk = _sample_chunk()

        assert await cache.get(tenant_a, "p99", "hybrid_rerank", 5, 15, None) is None
        await cache.set(tenant_a, "p99", "hybrid_rerank", 5, 15, None, [chunk])

        hit_a = await cache.get(tenant_a, "p99", "hybrid_rerank", 5, 15, None)
        assert hit_a is not None
        assert len(hit_a) == 1
        assert hit_a[0].chunk_id == chunk.chunk_id

        # Tenant B must never see Tenant A's cached results
        assert await cache.get(tenant_b, "p99", "hybrid_rerank", 5, 15, None) is None

        # O(1) epoch invalidation clears Tenant A's cached entry immediately
        await cache.invalidate_tenant(tenant_a)
        assert await cache.get(tenant_a, "p99", "hybrid_rerank", 5, 15, None) is None

    asyncio.run(_run())
