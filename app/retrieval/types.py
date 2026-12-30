from __future__ import annotations

import uuid
from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedChunk:
    """Normalized chunk hit shared across dense, BM25, RRF, and rerank stages."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int
    section: str | None
    chunk_type: str
    text: str
    score: float
