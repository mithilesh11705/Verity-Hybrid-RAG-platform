from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class EvidenceTarget:
    """Ground-truth evidence pointer labeled by document, page, and span (not chunk ID)."""

    filename: str
    page: int
    answer_span: str


def _is_relevant_chunk(
    chunk_filename: str,
    chunk_page: int,
    chunk_text: str,
    target: EvidenceTarget,
) -> bool:
    if chunk_filename != target.filename or chunk_page != target.page:
        return False
    return target.answer_span.lower() in chunk_text.lower()


def recall_at_k(
    retrieved: Sequence[tuple[str, int, str]],
    targets: Sequence[EvidenceTarget],
    k: int = 5,
) -> float:
    """Share of required evidence spans found in the top-k retrieved chunks."""
    if not targets:
        return 0.0
    top_k = retrieved[:k]
    found = 0
    for target in targets:
        if any(_is_relevant_chunk(fn, pg, txt, target) for fn, pg, txt in top_k):
            found += 1
    return found / len(targets)


def mrr_at_k(
    retrieved: Sequence[tuple[str, int, str]],
    targets: Sequence[EvidenceTarget],
    k: int = 5,
) -> float:
    """Reciprocal rank of the first chunk matching any target span, else 0.0."""
    if not targets:
        return 0.0
    for rank, (fn, pg, txt) in enumerate(retrieved[:k], start=1):
        if any(_is_relevant_chunk(fn, pg, txt, target) for target in targets):
            return 1.0 / rank
    return 0.0


def refusal_accuracy(predictions: Sequence[bool], expected_unanswerable: Sequence[bool]) -> float:
    """Share of unanswerable questions correctly refused."""
    total = sum(1 for flag in expected_unanswerable if flag)
    if total == 0:
        return 1.0
    correct = sum(
        1
        for pred, unans in zip(predictions, expected_unanswerable, strict=True)
        if unans and pred
    )
    return correct / total


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile for small latency arrays."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]
