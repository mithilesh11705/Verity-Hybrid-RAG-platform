from __future__ import annotations

import asyncio
import math
import re
import threading
from dataclasses import replace
from typing import Protocol

from app.config import Settings
from app.retrieval.types import RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+")


class Reranker(Protocol):
    """Protocol for second-stage rerankers."""

    model_name: str

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class LexicalReranker:
    """Lightweight token-overlap reranker used for offline tests and CI."""

    def __init__(self) -> None:
        self.model_name = "lexical-overlap-reranker-v1"

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        q_tokens = set(_WORD_RE.findall(query.lower()))
        if not q_tokens or not candidates:
            return candidates[:top_k]

        scored: list[RetrievedChunk] = []
        for chunk in candidates:
            c_tokens = set(_WORD_RE.findall(chunk.text.lower()))
            overlap = len(q_tokens & c_tokens)
            score = overlap / len(q_tokens)
            scored.append(replace(chunk, score=score))

        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


class CrossEncoderReranker:
    """Cross-encoder reranker (default: cross-encoder/ms-marco-MiniLM-L-6-v2).

    Scores (query, chunk_text) pairs jointly over the top-N fused candidates and
    normalizes logits via sigmoid into (0, 1) for consistent threshold checks.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: object | None = None
        self._lock = threading.Lock()

    def _load(self) -> object:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def _score_sync(self, query: str, texts: list[str]) -> list[float]:
        model = self._load()
        pairs = [(query, text) for text in texts]
        raw_scores = model.predict(pairs)  # type: ignore[attr-defined]
        normalized: list[float] = []
        for val in raw_scores:
            fval = float(val)
            # Sigmoid maps unbounded logits cleanly to (0, 1)
            if fval >= 0:
                prob = 1.0 / (1.0 + math.exp(-fval))
            else:
                exp_val = math.exp(fval)
                prob = exp_val / (1.0 + exp_val)
            normalized.append(prob)
        return normalized

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scores = await asyncio.to_thread(
            self._score_sync,
            query,
            [c.text for c in candidates],
        )
        scored = [replace(c, score=s) for c, s in zip(candidates, scores, strict=True)]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


def build_reranker(settings: Settings) -> Reranker:
    """Instantiate the configured reranker backend."""
    if settings.reranker_provider == "lexical":
        return LexicalReranker()
    return CrossEncoderReranker(model_name=settings.reranker_model)
