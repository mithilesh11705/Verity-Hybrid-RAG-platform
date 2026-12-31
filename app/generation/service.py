from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import QueryRequest
from app.config import Settings
from app.db.models import QueryLog
from app.generation.citations import validate_citations
from app.generation.pricing import estimate_cost_usd
from app.generation.prompts import REFUSAL_MESSAGE, build_messages
from app.generation.provider import LLMProvider
from app.logging import request_id_var
from app.metrics import LLM_COST_USD_TOTAL, LLM_TOKENS_TOTAL
from app.retrieval.service import RetrievalService


def _sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n"


class GenerationService:
    """Runs retrieve -> evidence check -> SSE stream -> citation validation -> log."""

    def __init__(
        self,
        retrieval: RetrievalService,
        llm: LLMProvider,
        settings: Settings,
    ) -> None:
        self._retrieval = retrieval
        self._llm = llm
        self._settings = settings

    async def stream_answer(
        self,
        session: AsyncSession,
        tenant_id: uuid.UUID,
        payload: QueryRequest,
    ) -> AsyncIterator[str]:
        outcome = await self._retrieval.search(
            session=session,
            query=payload.question,
            top_k=payload.top_k,
            strategy=payload.strategy,
            document_ids=payload.document_ids,
            tenant_id=tenant_id,
        )
        timings = dict(outcome.stage_latencies_ms)
        chunks = outcome.chunks

        sources_payload = [
            {
                "chunk_id": str(c.chunk_id),
                "document_id": str(c.document_id),
                "filename": c.filename,
                "page": c.page,
                "section": c.section,
                "chunk_type": c.chunk_type,
                "score": round(c.score, 4),
            }
            for c in chunks
        ]
        yield _sse("sources", {"sources": sources_payload, "stage_latencies_ms": timings})

        # Evidence sufficiency gate for reranked or empty results
        top_score = chunks[0].score if chunks else 0.0
        insufficient = not chunks or (
            payload.strategy == "hybrid_rerank" and top_score < self._settings.min_evidence_score
        )
        if insufficient:
            yield _sse("token", {"text": REFUSAL_MESSAGE})
            await self._record_log(
                session=session,
                tenant_id=tenant_id,
                question=payload.question,
                strategy=payload.strategy,
                chunk_ids=[c.chunk_id for c in chunks],
                timings=timings,
                input_tokens=0,
                output_tokens=0,
                cost_usd=0.0,
                refused=True,
            )
            yield _sse(
                "done",
                {
                    "refused": True,
                    "citations": [],
                    "rejected_citation_ids": [],
                    "usage": {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
                    "stage_latencies_ms": timings,
                },
            )
            return

        messages = build_messages(payload.question, chunks)
        gen_start = time.perf_counter()
        full_parts: list[str] = []
        model_used = self._llm.model_name
        input_tokens = 0
        output_tokens = 0

        try:
            async for event in self._llm.stream_chat(messages):
                if event.delta:
                    full_parts.append(event.delta)
                    yield _sse("token", {"text": event.delta})
                if event.done:
                    model_used = event.model or model_used
                    input_tokens = event.input_tokens
                    output_tokens = event.output_tokens
        except Exception as exc:
            yield _sse("error", {"code": "llm_error", "message": str(exc)})
            return

        timings["generation_ms"] = round((time.perf_counter() - gen_start) * 1000.0, 2)
        full_text = "".join(full_parts)
        validation = validate_citations(full_text, chunks)
        refused = REFUSAL_MESSAGE.lower() in validation.cleaned_text.lower()

        cost = estimate_cost_usd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            input_cost_per_1m=self._settings.llm_input_cost_per_1m,
            output_cost_per_1m=self._settings.llm_output_cost_per_1m,
        )

        LLM_TOKENS_TOTAL.labels(direction="input", model=model_used).inc(input_tokens)
        LLM_TOKENS_TOTAL.labels(direction="output", model=model_used).inc(output_tokens)
        LLM_COST_USD_TOTAL.labels(model=model_used).inc(float(cost))

        await self._record_log(
            session=session,
            tenant_id=tenant_id,
            question=payload.question,
            strategy=payload.strategy,
            chunk_ids=[c.chunk_id for c in chunks],
            timings=timings,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=float(cost),
            refused=refused,
        )

        citations_payload = [
            {
                "chunk_id": str(c.chunk_id),
                "document_id": str(c.document_id),
                "filename": c.filename,
                "page": c.page,
                "section": c.section,
            }
            for c in validation.valid_citations
        ]
        yield _sse(
            "done",
            {
                "model": model_used,
                "refused": refused,
                "citations": citations_payload,
                "rejected_citation_ids": validation.rejected_ids,
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "cost_usd": float(cost),
                },
                "stage_latencies_ms": timings,
            },
        )

    async def _record_log(
        self,
        session: AsyncSession,
        tenant_id: uuid.UUID,
        question: str,
        strategy: str,
        chunk_ids: list[uuid.UUID],
        timings: dict[str, float],
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        refused: bool,
    ) -> None:
        from decimal import Decimal

        log = QueryLog(
            tenant_id=tenant_id,
            request_id=request_id_var.get(),
            question=question,
            strategy=strategy,
            chunk_ids=chunk_ids,
            stage_latencies_ms=timings,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=Decimal(str(cost_usd)),
            refused=refused,
        )
        session.add(log)
        await session.flush()
