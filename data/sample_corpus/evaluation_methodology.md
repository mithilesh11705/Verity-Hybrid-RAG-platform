# Evaluation Methodology and Faithfulness Scoring

<!-- page: 1 -->

## Golden Set Design

The evaluation golden set is partitioned into two disjoint splits: `tune` (used for chunk-size, overlap, and threshold tuning) and `holdout` (run once at release time to prevent overfitting). Each question is labeled by `(filename, page, answer_span)` rather than mutable chunk UUIDs so chunking experiments do not invalidate labels.

## Metrics Definitions

| Metric | Formula / Definition | Target Scope |
| --- | --- | --- |
| `Recall@5` | Share of required evidence spans present in top 5 chunks | Answerable questions |
| `MRR@5` | Mean of `1 / rank` of first matching chunk (0 if absent) | Answerable questions |
| `Refusal Accuracy` | Share of unanswerable questions correctly refused | Unanswerable questions |
| `Faithfulness` | `supported_claims / total_claims` judged against cited chunks | Generated answers |

<!-- page: 2 -->

## Evidence Sufficiency Gate

When `strategy` is `hybrid_rerank`, Verity compares the top reranked sigmoid score against `MIN_EVIDENCE_SCORE` (default `0.15`). If the score falls below `0.15` or zero chunks are retrieved, Verity short-circuits generation and emits `REFUSAL_MESSAGE` without calling the LLM, guaranteeing zero hallucinated answers on out-of-domain queries.
