from __future__ import annotations

from dataclasses import replace
import uuid

from app.retrieval.types import RetrievedChunk


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists with Reciprocal Rank Fusion: sum(1 / (k + rank)).

    Rank is 1-indexed per standard RRF definition. Pure rank-based fusion avoids
    combining incompatible score scales (e.g., cosine similarity vs BM25).
    """
    scores: dict[uuid.UUID, float] = {}
    items: dict[uuid.UUID, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if chunk.chunk_id not in items:
                items[chunk.chunk_id] = chunk

    ordered = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    if top_k is not None:
        ordered = ordered[:top_k]

    return [replace(items[chunk_id], score=score) for chunk_id, score in ordered]
