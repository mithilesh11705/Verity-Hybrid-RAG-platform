from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RetrievalStrategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]
DocumentStatus = Literal["pending", "processing", "ready", "failed"]


class DocumentUploadResponse(BaseModel):
    document_id: uuid.UUID
    job_id: str | None = None
    filename: str
    status: DocumentStatus
    duplicate: bool = False


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    content_type: str
    sha256: str
    status: DocumentStatus
    error: str | None = None
    page_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=30)
    strategy: RetrievalStrategy = "hybrid_rerank"
    document_ids: list[uuid.UUID] | None = None


class SearchResultItem(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int
    section: str | None = None
    chunk_type: str
    text: str
    score: float
    rank: int


class SearchResponse(BaseModel):
    query: str
    strategy: RetrievalStrategy
    results: list[SearchResultItem]
    stage_latencies_ms: dict[str, float]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)
    strategy: RetrievalStrategy = "hybrid_rerank"
    document_ids: list[uuid.UUID] | None = None


class CitationItem(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page: int
    section: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    checks: dict[str, str] = Field(default_factory=dict)
