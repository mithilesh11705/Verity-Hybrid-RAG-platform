from __future__ import annotations

import uuid

from app.generation.citations import validate_citations
from app.generation.pricing import estimate_cost_usd
from app.retrieval.types import RetrievedChunk


def _chunk(cid: uuid.UUID, text: str = "sample") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=uuid.uuid4(),
        filename="doc.md",
        page=1,
        section="Intro",
        chunk_type="text",
        text=text,
        score=0.9,
    )


def test_validate_citations_keeps_only_retrieved_ids() -> None:
    c1 = _chunk(uuid.uuid4())
    c2 = _chunk(uuid.uuid4())
    fake_id = uuid.uuid4()

    answer = f"Claim A [{c1.chunk_id}]. Hallucinated [{fake_id}]. Claim B [{c2.chunk_id}] [{c1.chunk_id}]."
    result = validate_citations(answer, [c1, c2])

    assert [c.chunk_id for c in result.valid_citations] == [c1.chunk_id, c2.chunk_id]
    assert result.rejected_ids == [str(fake_id)]
    assert str(fake_id) not in result.cleaned_text
    assert str(c1.chunk_id) in result.cleaned_text


def test_estimate_cost_usd() -> None:
    cost = estimate_cost_usd(
        input_tokens=1_000_000,
        output_tokens=500_000,
        input_cost_per_1m=0.15,
        output_cost_per_1m=0.60,
    )
    assert str(cost) == "0.45000000"
