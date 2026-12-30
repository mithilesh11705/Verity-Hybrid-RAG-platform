from __future__ import annotations

import asyncio
import hashlib
import json
import math
import threading
from typing import Protocol

from redis.asyncio import Redis

from app.config import Settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Protocol for text embedding backends."""

    model_name: str
    dim: int

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, query: str) -> list[float]: ...


class HashEmbedder:
    """Deterministic lightweight embedder for offline unit tests and CI.

    Produces normalized bag-of-words hashed vectors so lexical overlap correlates
    with cosine similarity without downloading neural weights.
    """

    def __init__(self, dim: int = 384) -> None:
        self.model_name = "hash-embedder-v1"
        self.dim = dim

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = [t.strip(".,:;!?()[]{}\"'|").lower() for t in text.split()]
        for token in tokens:
            if not token:
                continue
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    async def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class BGEEmbedder:
    """Local sentence-transformers embedder for BAAI/bge-small-en-v1.5 (384-dim)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dim: int = 384,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.dim = dim
        self._batch_size = batch_size
        self._model: object | None = None
        self._lock = threading.Lock()

    def _load(self) -> object:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _encode_sync(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        embeddings = model.encode(  # type: ignore[attr-defined]
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [row.tolist() for row in embeddings]

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._encode_sync, texts)

    async def embed_query(self, query: str) -> list[float]:
        prefixed = f"{BGE_QUERY_PREFIX}{query}"
        vectors = await asyncio.to_thread(self._encode_sync, [prefixed])
        return vectors[0]


class CachedEmbedder:
    """Wraps any Embedder with a Redis cache keyed by model name and text hash."""

    def __init__(
        self,
        inner: Embedder,
        redis: Redis | None,
        ttl_seconds: int = 604800,
    ) -> None:
        self._inner = inner
        self._redis = redis
        self._ttl_seconds = ttl_seconds
        self.model_name = inner.model_name
        self.dim = inner.dim

    def _cache_key(self, kind: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return f"emb:{self.model_name}:{kind}:{digest}"

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts or self._redis is None:
            return await self._inner.embed_documents(texts)

        keys = [self._cache_key("doc", t) for t in texts]
        cached_values = await self._redis.mget(keys)

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, raw in enumerate(cached_values):
            if raw is not None:
                results[idx] = json.loads(raw)
            else:
                missing_indices.append(idx)
                missing_texts.append(texts[idx])

        if missing_texts:
            computed = await self._inner.embed_documents(missing_texts)
            pipe = self._redis.pipeline(transaction=False)
            for idx, vec in zip(missing_indices, computed, strict=True):
                results[idx] = vec
                pipe.setex(keys[idx], self._ttl_seconds, json.dumps(vec))
            await pipe.execute()

        return [vec for vec in results if vec is not None]

    async def embed_query(self, query: str) -> list[float]:
        if self._redis is None:
            return await self._inner.embed_query(query)

        key = self._cache_key("qry", query)
        cached = await self._redis.get(key)
        if cached is not None:
            vec: list[float] = json.loads(cached)
            return vec

        computed = await self._inner.embed_query(query)
        await self._redis.setex(key, self._ttl_seconds, json.dumps(computed))
        return computed


def build_embedder(settings: Settings, redis: Redis | None = None) -> Embedder:
    """Construct the configured embedder wrapped with optional Redis caching."""
    inner: Embedder
    if settings.embedding_provider == "hash":
        inner = HashEmbedder(dim=settings.embedding_dim)
    else:
        inner = BGEEmbedder(
            model_name=settings.embedding_model,
            dim=settings.embedding_dim,
            batch_size=settings.embedding_batch_size,
        )
    return CachedEmbedder(
        inner=inner,
        redis=redis,
        ttl_seconds=settings.embedding_cache_ttl_seconds,
    )
