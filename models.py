"""Multi-provider model registry, pricing, and a deterministic mock executor.

This module is the *world*: it knows the true cost and the true quality each model
delivers on each kind of task. Minima does NOT see this table — it only sees the
outcomes we report back via feedback, and it has to *learn* the shape of it.

Prices are USD per 1,000,000 tokens (input / output), editable at the top.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

# --- Tier / difficulty capability scale -------------------------------------
TIER_RANK = {"cheap": 1, "mid": 2, "premium": 3}
DIFFICULTY_RANK = {"easy": 1, "medium": 2, "hard": 3}

# --- Model registry (multi-provider) ----------------------------------------
@dataclass(frozen=True)
class Model:
    model_id: str
    provider: str
    tier: str
    input_price: float   # USD / 1M input tokens
    output_price: float  # USD / 1M output tokens


MODELS: list[Model] = [
    # cheap tier
    Model("gpt-4o-mini",       "openai",    "cheap",   0.15,  0.60),
    Model("claude-haiku-4-5",  "anthropic", "cheap",   1.00,  5.00),
    # mid tier
    Model("claude-sonnet-4-6", "anthropic", "mid",     3.00, 15.00),
    Model("gpt-4o",            "openai",    "mid",     2.50, 10.00),
    # premium tier
    Model("claude-opus-4-8",   "anthropic", "premium", 15.00, 75.00),
]

MODELS_BY_ID = {m.model_id: m for m in MODELS}

# Flat token assumption used for cold-start cost *estimates* (before real data).
TOKENS_PRIOR = (600, 400)  # (input, output)

# Output-token budget per review kind — bigger tasks emit more reasoning.
_OUT_TOKENS_BY_KIND = {
    "summary": 150,
    "style": 130,
    "tests": 420,
    "logic": 520,
    "security": 640,
    "architecture": 560,
}


@dataclass
class Outcome:
    text: str
    in_tokens: int
    out_tokens: int
    cost_usd: float
    quality_score: float


def estimate_cost(model_id: str, in_tokens: int, out_tokens: int) -> float:
    """Dollar cost for a given token count on a given model."""
    m = MODELS_BY_ID[model_id]
    return (in_tokens * m.input_price + out_tokens * m.output_price) / 1_000_000


def _deterministic_jitter(key: str, spread: float) -> float:
    """Stable pseudo-noise in [-spread, +spread] — reproducible across runs."""
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    unit = (h % 1000) / 999.0          # 0..1
    return (unit * 2 - 1) * spread      # -spread..+spread


def ground_truth_quality(task, tier: str) -> float:
    """The TRUE quality a tier delivers on this task. Minima never sees this."""
    gap = TIER_RANK[tier] - DIFFICULTY_RANK[task.difficulty]
    if gap >= 0:
        base = 0.92 + 0.03 * min(gap, 2)   # capable enough: 0.92 / 0.95 / 0.98
    elif gap == -1:
        base = 0.64                         # one tier short: borderline, misses subtle issues
    else:
        base = 0.30                         # under-powered: misses the real problem
    jitter = _deterministic_jitter(f"{task.cluster}:{tier}:{task.kind}", 0.015)
    return max(0.0, min(1.0, base + jitter))


def _token_counts(task) -> tuple[int, int]:
    sig = task.signals
    in_tokens = 200 + 40 * sig.get("files_touched", 1) + 6 * sig.get("lines_changed", 0)
    out_tokens = _OUT_TOKENS_BY_KIND.get(task.kind, 300)
    return in_tokens, out_tokens


def execute(model_id: str, task) -> Outcome:
    """Run a task on a model (mocked, deterministic). Returns cost + quality_score."""
    m = MODELS_BY_ID[model_id]
    in_tokens, out_tokens = _token_counts(task)
    cost = estimate_cost(model_id, in_tokens, out_tokens)
    quality = ground_truth_quality(task, m.tier)
    text = f"[{model_id}] reviewed {task.kind} ({task.cluster}) -> quality {quality:.2f}"
    return Outcome(text=text, in_tokens=in_tokens, out_tokens=out_tokens, cost_usd=cost, quality_score=quality)
