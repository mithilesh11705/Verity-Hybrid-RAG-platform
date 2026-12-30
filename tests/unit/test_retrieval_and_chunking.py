from __future__ import annotations

import uuid
from pathlib import Path

from app.ingest.chunkers import chunk_elements
from app.ingest.parsers import parse_text_or_markdown
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.types import RetrievedChunk


def _make_chunk(cid: uuid.UUID, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=uuid.uuid4(),
        filename="sample.md",
        page=1,
        section="Section",
        chunk_type="text",
        text=text,
        score=score,
    )


def test_rrf_prioritizes_consensus_document() -> None:
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    dense = [_make_chunk(a, "a", 0.9), _make_chunk(b, "b", 0.8)]
    bm25 = [_make_chunk(b, "b", 12.5), _make_chunk(c, "c", 9.0)]

    fused = reciprocal_rank_fusion([dense, bm25], rrf_k=60)
    assert fused[0].chunk_id == b
    assert len(fused) == 3
    expected_b = 1.0 / 62 + 1.0 / 61
    assert abs(fused[0].score - expected_b) < 1e-9


def test_markdown_parser_keeps_tables_intact() -> None:
    sample_path = Path("data/sample_corpus/sla_and_error_codes.md")
    elements, pages = parse_text_or_markdown(sample_path)
    assert pages == 2
    tables = [e for e in elements if e.chunk_type == "table"]
    assert len(tables) == 2

    chunks = chunk_elements(elements, chunk_size_tokens=384, chunk_overlap_tokens=48)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 2
    assert "ERR_RATE_429" in table_chunks[1].text
    assert "180 ms" in table_chunks[0].text
