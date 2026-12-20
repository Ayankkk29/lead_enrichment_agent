"""Token + cost accounting."""
from __future__ import annotations

from .config import Settings
from .schemas import UsageStats


def estimate_cost(settings: Settings, input_tokens: int, output_tokens: int) -> float:
    cost = (
        input_tokens / 1_000_000 * settings.price_in_per_mtok
        + output_tokens / 1_000_000 * settings.price_out_per_mtok
    )
    return round(cost, 6)


def add_call(usage: UsageStats, settings: Settings, input_tokens: int, output_tokens: int) -> None:
    """Accumulate one LLM call into ``usage`` (in place)."""
    usage.llm_calls += 1
    usage.input_tokens += input_tokens
    usage.output_tokens += output_tokens
    usage.estimated_cost_usd = estimate_cost(settings, usage.input_tokens, usage.output_tokens)
