from __future__ import annotations

from evals.metrics import EvidenceTarget, mrr_at_k, recall_at_k, refusal_accuracy


def test_recall_and_mrr_at_k() -> None:
    retrieved = [
        ("other.md", 1, "unrelated text"),
        ("sla.md", 2, "handle ERR_RATE_429 with backoff"),
        ("arch.md", 1, "uses iterative_scan"),
    ]
    targets = [
        EvidenceTarget(filename="sla.md", page=2, answer_span="ERR_RATE_429"),
        EvidenceTarget(filename="arch.md", page=1, answer_span="iterative_scan"),
    ]
    assert recall_at_k(retrieved, targets, k=5) == 1.0
    assert recall_at_k(retrieved, targets, k=2) == 0.5
    assert mrr_at_k(retrieved, targets, k=5) == 0.5
    assert mrr_at_k(retrieved, targets, k=1) == 0.0


def test_refusal_accuracy() -> None:
    preds = [True, False, False, True]
    unanswerable = [True, True, False, False]
    assert refusal_accuracy(preds, unanswerable) == 0.5
