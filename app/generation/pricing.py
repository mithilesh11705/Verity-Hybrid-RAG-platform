from __future__ import annotations

from decimal import Decimal


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> Decimal:
    """Estimate USD cost for a single LLM call using per-1M token rates."""
    input_cost = (Decimal(max(0, input_tokens)) / Decimal("1000000")) * Decimal(
        str(input_cost_per_1m)
    )
    output_cost = (Decimal(max(0, output_tokens)) / Decimal("1000000")) * Decimal(
        str(output_cost_per_1m)
    )
    return (input_cost + output_cost).quantize(Decimal("0.00000001"))


def approximate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~4 chars/token) when streaming omits usage."""
    if not text:
        return 0
    return max(1, len(text) // 4)
