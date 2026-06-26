"""Pricing for actual_cost_usd. Prices are USD per 1,000,000 tokens (input, output).

The fallback table covers common models; at runtime we prefer Minima's live catalog
(`merge_catalog`) so we don't depend on these staying current. Matching is by
case-insensitive substring of the model_id, longest match wins.
"""

from __future__ import annotations

# substring -> (input_price_per_1M, output_price_per_1M). Approximate; catalog overrides.
_FALLBACK: dict[str, tuple[float, float]] = {
    "claude-opus": (15.0, 75.0),
    "claude-sonnet": (3.0, 15.0),
    "claude-haiku": (1.0, 5.0),
    "gemini-2.5-pro": (1.25, 10.0),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-1.5-pro": (1.25, 5.0),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-flash": (0.30, 2.50),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.0),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.0, 8.0),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.0, 8.0),
}

# Runtime overrides from Minima's catalog, keyed by exact model_id.
_CATALOG: dict[str, tuple[float, float]] = {}


def merge_catalog(entries: dict[str, tuple[float, float]]) -> None:
    """entries: {model_id: (input_per_1M, output_per_1M)} from minima.models()."""
    _CATALOG.update({k: v for k, v in entries.items() if v and v[0] is not None})


def price_for(model_id: str) -> tuple[float, float] | None:
    if model_id in _CATALOG:
        return _CATALOG[model_id]
    mid = model_id.lower()
    best, best_len = None, 0
    for key, price in _FALLBACK.items():
        if key in mid and len(key) > best_len:
            best, best_len = price, len(key)
    return best


def cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float | None:
    p = price_for(model_id)
    if p is None:
        return None
    return (input_tokens * p[0] + output_tokens * p[1]) / 1_000_000
