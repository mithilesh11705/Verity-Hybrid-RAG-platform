from __future__ import annotations

from dataclasses import dataclass
import re
import uuid

from app.retrieval.types import RetrievedChunk

_CITATION_RE = re.compile(
    r"\[([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\]"
)


@dataclass(frozen=True)
class CitationValidationResult:
    """Result of validating model-emitted chunk IDs against retrieved chunks."""

    cleaned_text: str
    valid_citations: list[RetrievedChunk]
    rejected_ids: list[str]


def validate_citations(
    answer_text: str,
    retrieved_chunks: list[RetrievedChunk],
) -> CitationValidationResult:
    """Verify every [uuid] citation belongs to the retrieved set; strip hallucinated IDs.

    Code guarantees that no unretrieved IDs survive in the final citations list.
    Claim-level semantic support is measured separately by the faithfulness judge.
    """
    by_id: dict[str, RetrievedChunk] = {str(c.chunk_id).lower(): c for c in retrieved_chunks}
    seen_valid: set[str] = set()
    valid_chunks: list[RetrievedChunk] = []
    rejected_ids: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        raw_id = match.group(1)
        key = raw_id.lower()
        if key in by_id:
            if key not in seen_valid:
                seen_valid.add(key)
                valid_chunks.append(by_id[key])
            return match.group(0)
        if raw_id not in rejected_ids:
            rejected_ids.append(raw_id)
        return ""

    cleaned = _CITATION_RE.sub(_replace, answer_text)
    cleaned = re.sub(r"  +", " ", cleaned).strip()
    return CitationValidationResult(
        cleaned_text=cleaned,
        valid_citations=valid_chunks,
        rejected_ids=rejected_ids,
    )


def parse_uuid_safe(value: str) -> uuid.UUID | None:
    try:
        return uuid.UUID(value)
    except ValueError:
        return None
