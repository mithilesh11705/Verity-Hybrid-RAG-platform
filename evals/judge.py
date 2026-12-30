from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from app.generation.provider import LLMProvider
from app.retrieval.types import RetrievedChunk

_JUDGE_SYSTEM = """You are a strict faithfulness evaluator for a RAG system.
Given a question, retrieved source chunks, and an assistant answer:
1. Extract the factual claims in the answer.
2. Mark each claim as supported ONLY if the retrieved chunks explicitly support it.
3. Return strict JSON with keys: supported_claims (int), total_claims (int), faithfulness (float 0..1), rationale (string).
Do not include markdown fences."""


@dataclass(frozen=True)
class FaithfulnessResult:
    supported_claims: int
    total_claims: int
    faithfulness: float
    rationale: str


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


async def judge_faithfulness(
    llm: LLMProvider,
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
) -> FaithfulnessResult:
    """Evaluate claim-level faithfulness of an answer against cited chunks."""
    context = "\n\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)
    messages = [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {
            "role": "user",
            "content": f"Question: {question}\n\nSources:\n{context}\n\nAnswer:\n{answer}",
        },
    ]
    event = await llm.complete_chat(messages, max_tokens=256, temperature=0.0)
    parsed = _extract_json(event.delta)
    if not parsed:
        return FaithfulnessResult(
            supported_claims=0,
            total_claims=0,
            faithfulness=0.0,
            rationale="Judge returned non-JSON response.",
        )
    supported = int(parsed.get("supported_claims", 0) or 0)
    total = int(parsed.get("total_claims", 0) or 0)
    score = float(parsed.get("faithfulness", (supported / total) if total else 0.0) or 0.0)
    return FaithfulnessResult(
        supported_claims=supported,
        total_claims=total,
        faithfulness=max(0.0, min(1.0, score)),
        rationale=str(parsed.get("rationale", "")),
    )
