"""Statistics and cost for comparing models: confidence intervals and dollar cost per run."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    """USD per million tokens (Claude API, first-party, standard speed, no batch discount)."""

    input: float
    output: float
    cache_write: float  # 5-minute cache writes (what `cache_control: ephemeral` creates)
    cache_read: float


# Prices as of 2026-11. Check https://platform.claude.com/docs/en/about-claude/pricing before relying
# on absolute numbers, and update this table when prices change or new models ship.
PRICES: dict[str, Price] = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_write=5.00, cache_read=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_write=2.50, cache_read=0.10),
    # Haiku 5.5's rate for prompts up to 100K tokens; prompts in this env are far below that.
    "claude-haiku-5-5": Price(input=0.10, output=0.50, cache_write=0.125, cache_read=0.01),
}


def cost_usd(model: str, usage: dict[str, int]) -> float | None:
    """Dollar cost of the tokens in `usage`, or None for a model without a known price.

    `input_tokens` is uncached input only; cached tokens are reported separately by the API.
    Output includes thinking tokens, which are billed as output.
    """
    price = PRICES.get(model)
    if price is None:
        return None
    return (
        usage.get("input_tokens", 0) * price.input
        + usage.get("output_tokens", 0) * price.output
        + usage.get("cache_creation_input_tokens", 0) * price.cache_write
        + usage.get("cache_read_input_tokens", 0) * price.cache_read
    ) / 1_000_000


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate.

    Unlike the simple p +/- 1.96*sqrt(p(1-p)/n), it stays inside [0, 1] and behaves sensibly at
    0% and 100% and for the small sample sizes typical of these runs.
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def format_rate(successes: int, n: int) -> str:
    """e.g. '17/20 85% (64-95%)': passes, rate, and its 95% confidence interval."""
    if n == 0:
        return "-"
    lo, hi = wilson_interval(successes, n)
    return f"{successes}/{n} {successes / n:.0%} ({lo * 100:.0f}-{hi:.0%})"


def intervals_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Whether two (successes, n) rates have overlapping 95% intervals (a conservative 'not clearly different')."""
    lo_a, hi_a = wilson_interval(*a)
    lo_b, hi_b = wilson_interval(*b)
    return lo_a <= hi_b and lo_b <= hi_a


def measured_difficulty(passes_by_model: dict[str, list[bool]]) -> list[float]:
    """Difficulty of each scenario (seed) = the share of the compared models that failed it.

    `passes_by_model` maps model -> pass/fail per seed, with seeds in the same order for every model.
    0.0 means every model passed (the scenario tells the models apart not at all); 1.0 means every
    model failed. Meaningful only with 2+ models, and only relative to the models in this run.
    """
    runs = list(passes_by_model.values())
    return [sum(not run[i] for run in runs) / len(runs) for i in range(len(runs[0]))]


def weighted_success(passes: list[bool], difficulty: list[float]) -> float | None:
    """Success rate where each scenario counts by its difficulty, so scenarios every model passes
    don't count. None when no scenario has any weight (every model passed everything)."""
    total = sum(difficulty)
    if total == 0:
        return None
    return sum(d for p, d in zip(passes, difficulty) if p) / total


def format_usd(amount: float | None) -> str:
    if amount is None:
        return "n/a"
    if amount < 0.01:
        return f"${amount:.4f}"
    return f"${amount:.2f}"
