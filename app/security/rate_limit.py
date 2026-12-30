from __future__ import annotations

import time
import uuid

from redis.asyncio import Redis

from app.metrics import RATE_LIMIT_REJECTIONS_TOTAL


class RateLimitExceededError(Exception):
    """Raised when a tenant exceeds its configured requests-per-minute quota."""

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(f"Rate limit exceeded. Retry after {retry_after_seconds}s.")
        self.retry_after_seconds = retry_after_seconds


class SlidingWindowRateLimiter:
    """Redis sorted-set sliding-window rate limiter scoped per tenant."""

    def __init__(self, redis: Redis, window_seconds: int = 60) -> None:
        self._redis = redis
        self._window_seconds = window_seconds

    async def check(self, tenant_id: uuid.UUID, limit: int) -> None:
        """Allow the request or raise RateLimitExceededError."""
        now_ms = int(time.time() * 1000)
        window_start_ms = now_ms - (self._window_seconds * 1000)
        key = f"rl:tenant:{tenant_id}"
        member = f"{now_ms}:{uuid.uuid4().hex[:8]}"

        pipe = self._redis.pipeline(transaction=True)
        pipe.zremrangebyscore(key, 0, window_start_ms)
        pipe.zcard(key)
        pipe.zadd(key, {member: now_ms})
        pipe.expire(key, self._window_seconds + 5)
        results = await pipe.execute()

        current_count = int(results[1])
        if current_count >= limit:
            RATE_LIMIT_REJECTIONS_TOTAL.inc()
            await self._redis.zrem(key, member)
            raise RateLimitExceededError(retry_after_seconds=self._window_seconds)
