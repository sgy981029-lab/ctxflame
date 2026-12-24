"""Model pricing catalog and USD cost estimation (per 1M tokens).

NOTE: Built-in rates below are best-effort reference estimates and may drift as
providers change pricing or launch new snapshots. For exact billing alignment,
set `CTXFLAME_PRICING_FILE=/path/to/prices.json` to override or add models.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ctxflame.models import TokenUsage


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """Prices in USD per 1,000,000 tokens."""

    input_per_m: float
    output_per_m: float
    cached_input_per_m: float
    cache_write_per_m: float | None = None


# Prefix-matched pricing table (longest matching prefix wins).
MODEL_PRICES: dict[str, ModelPrice] = {
    # OpenAI (GPT-6 / GPT-5 / Reasoning + Legacy)
    "gpt-6.3-astra": ModelPrice(8.00, 40.00, 0.80),
    "gpt-6.2-sol": ModelPrice(2.00, 10.00, 0.20),
    "gpt-6.1-terra": ModelPrice(1.00, 5.00, 0.10),
    "gpt-6-luna": ModelPrice(0.10, 0.50, 0.01),
    "gpt-5.5": ModelPrice(5.00, 30.00, 0.50),
    "gpt-5.4": ModelPrice(2.50, 15.00, 0.25),
    "o4-mini": ModelPrice(1.10, 4.40, 0.275),
    "o3-mini": ModelPrice(1.10, 4.40, 0.55),
    "o3": ModelPrice(10.00, 40.00, 2.50),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60, 0.10),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40, 0.025),
    "gpt-4.1": ModelPrice(2.00, 8.00, 0.50),
    "gpt-4o-mini": ModelPrice(0.15, 0.60, 0.075),
    "gpt-4o": ModelPrice(2.50, 10.00, 1.25),
    # Anthropic (Claude 5.6 / 5.5 / Fable 5.2 + Legacy)
    "claude-fable-5-2": ModelPrice(8.00, 40.00, 0.20, 10.00),
    "claude-opus-5-6": ModelPrice(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": ModelPrice(2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": ModelPrice(0.10, 0.50, 0.01, 0.125),
    "claude-opus-4": ModelPrice(15.00, 75.00, 1.50, 18.75),
    "claude-sonnet-4": ModelPrice(3.00, 15.00, 0.30, 3.75),
    "claude-haiku-4": ModelPrice(0.80, 4.00, 0.08, 1.00),
    "claude-3-7-sonnet": ModelPrice(3.00, 15.00, 0.30, 3.75),
    "claude-3-5-sonnet": ModelPrice(3.00, 15.00, 0.30, 3.75),
    "claude-3-5-haiku": ModelPrice(0.80, 4.00, 0.08, 1.00),
    # Google Gemini (Gemini 4 / 3.x + Legacy)
    "gemini-4-carbon": ModelPrice(4.00, 20.00, 0.40),
    "gemini-4-neon": ModelPrice(3.00, 15.00, 0.30),
    "gemini-4-hydrogen": ModelPrice(1.50, 7.50, 0.15),
    "gemini-3.8-flash": ModelPrice(1.50, 7.50, 0.15),
    "gemini-3.7-flash": ModelPrice(1.50, 7.50, 0.15),
    "gemini-3.6-flash": ModelPrice(1.50, 7.50, 0.15),
    "gemini-3.5-flash-lite": ModelPrice(0.25, 1.50, 0.025),
    "gemini-3.1-flash-lite": ModelPrice(0.25, 1.50, 0.025),
    "gemini-3.1-pro": ModelPrice(2.00, 12.00, 0.20),
    "gemini-2.5-pro": ModelPrice(1.25, 10.00, 0.3125),
    "gemini-2.5-flash": ModelPrice(0.15, 0.60, 0.0375),
    # DeepSeek (V4 / V4.1-Flash + Legacy)
    "deepseek-v4.1-flash": ModelPrice(0.15, 0.60, 0.003),
    "deepseek-flash": ModelPrice(0.15, 0.60, 0.003),
    "deepseek-v4-pro": ModelPrice(0.70, 2.80, 0.07),
    "deepseek-reasoner": ModelPrice(0.70, 2.80, 0.07),
    "deepseek-chat": ModelPrice(0.15, 0.60, 0.003),
    "deepseek-v3": ModelPrice(0.27, 1.10, 0.07),
    "deepseek-r1": ModelPrice(0.55, 2.19, 0.14),
    # Qwen
    "qwen-max": ModelPrice(1.60, 6.40, 0.40),
    "qwen-plus": ModelPrice(0.40, 1.20, 0.10),
    "qwen3": ModelPrice(0.30, 1.20, 0.06),
}

DEFAULT_PRICE = ModelPrice(2.00, 10.00, 0.20)


def _load_custom_overrides() -> dict[str, ModelPrice]:
    """Optionally load custom pricing overrides from CTXFLAME_PRICING_FILE JSON."""
    path = os.environ.get("CTXFLAME_PRICING_FILE")
    if not path or not Path(path).is_file():
        return {}
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        out: dict[str, ModelPrice] = {}
        for k, v in raw.items():
            if isinstance(v, dict):
                out[k.lower()] = ModelPrice(
                    input_per_m=float(v["input_per_m"]),
                    output_per_m=float(v["output_per_m"]),
                    cached_input_per_m=float(v.get("cached_input_per_m", float(v["input_per_m"]) * 0.1)),
                    cache_write_per_m=float(v["cache_write_per_m"]) if "cache_write_per_m" in v else None,
                )
        return out
    except Exception:
        return {}


def lookup_price(model: str) -> ModelPrice:
    """Resolve model pricing using normalized longest-prefix matching."""
    norm = (model or "").strip().lower()
    if "/" in norm:
        norm = norm.split("/", 1)[1]

    catalog = {**MODEL_PRICES, **_load_custom_overrides()}
    best_key = ""
    best_price = DEFAULT_PRICE
    for prefix, price in catalog.items():
        if norm.startswith(prefix) and len(prefix) > len(best_key):
            best_key = prefix
            best_price = price
    return best_price


def compute_cost_usd(model: str, usage: TokenUsage) -> tuple[float, float]:
    """Return `(total_cost_usd, cache_savings_usd)` for a single turn."""
    price = lookup_price(model)
    cached = min(usage.cached_input_tokens, usage.input_tokens)
    cache_write = max(0, usage.cache_creation_tokens)
    uncached_input = max(0, usage.input_tokens - cached - cache_write)

    write_rate = price.cache_write_per_m if price.cache_write_per_m is not None else price.input_per_m
    input_cost = (
        uncached_input * price.input_per_m
        + cached * price.cached_input_per_m
        + cache_write * write_rate
    ) / 1_000_000.0
    output_cost = (usage.output_tokens * price.output_per_m) / 1_000_000.0

    cache_savings = (cached * max(0.0, price.input_per_m - price.cached_input_per_m)) / 1_000_000.0
    return round(input_cost + output_cost, 6), round(cache_savings, 6)


def estimate_tokens_cost_usd(model: str, input_tokens: int, *, cached: bool = False) -> float:
    """Estimate input-side USD cost for a given number of tokens."""
    price = lookup_price(model)
    rate = price.cached_input_per_m if cached else price.input_per_m
    return round((max(0, input_tokens) * rate) / 1_000_000.0, 6)
