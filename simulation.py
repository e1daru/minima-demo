"""Progression driver: stream PRs through Minima's recommend -> execute -> feedback loop.

Feedback is applied in a batch at the end of each cycle (memory is frozen *within* a
cycle) so the cold -> warming -> mature progression reads as clean, staged steps in the
dashboard. Fully deterministic — no wall-clock, no RNG.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import models
from decompose import decompose
from minima import SimulatedMinima

DIFFS_DIR = os.path.join(os.path.dirname(__file__), "diffs")
DEFAULT_STREAM = ["update_readme.diff", "add_pagination.diff", "auth_token_refresh.diff"]

# A security/logic finding counts as "caught" only at this realized quality or better.
CATCH_THRESHOLD = 0.85


def load_diff(name: str) -> str:
    with open(os.path.join(DIFFS_DIR, name), encoding="utf-8") as fh:
        return fh.read()


@dataclass
class CycleMetric:
    cycle: int
    phase: str
    n_prior: int
    n_memory: int
    n_reasoner: int
    total_cost: float
    baseline_cost: float
    savings_pct: float
    avg_quality: float
    bug_caught: bool
    model_mix: dict = field(default_factory=dict)


@dataclass
class ProgressionReport:
    cycles: list[CycleMetric]
    savings: dict
    calibration: list[dict]
    tradeoff: int
    task_log: list  # (cycle, diff, task, recommendation, outcome) for the final cycle


def run_progression(
    cycles: int = 6,
    tradeoff: int = 5,
    stream: list[str] | None = None,
) -> ProgressionReport:
    stream = stream or DEFAULT_STREAM
    diffs = {name: load_diff(name) for name in stream}
    minima = SimulatedMinima()

    premium_id = max(models.MODELS, key=lambda m: models.TIER_RANK[m.tier]).model_id
    cycle_metrics: list[CycleMetric] = []
    last_cycle_log: list = []

    for c in range(1, cycles + 1):
        records = []  # (diff_name, task, rec, outcome)
        for name in stream:
            for task in decompose(diffs[name]):
                rec = minima.recommend(task, cost_quality_tradeoff=tradeoff)
                outcome = models.execute(rec.model_id, task)
                records.append((name, task, rec, outcome))

        # --- metrics for this cycle (computed before applying feedback) ---
        total = sum(o.cost_usd for *_, o in records)
        baseline = sum(
            models.estimate_cost(premium_id, o.in_tokens, o.out_tokens) for *_, o in records
        )
        n_prior = sum(1 for _, _, r, _ in records if r.decision_basis == "prior")
        n_memory = sum(1 for _, _, r, _ in records if r.decision_basis == "memory")
        n_reasoner = sum(1 for _, _, r, _ in records if r.reasoner_fired)
        avg_q = sum(o.quality_score for *_, o in records) / len(records)

        if n_prior == len(records):
            phase = "cold start"
        elif all(r.cost_basis == "rescaled" for _, _, r, _ in records):
            phase = "mature"
        else:
            phase = "warming"

        bug_records = [o for _, t, _, o in records if t.kind == "security"]
        bug_caught = all(o.quality_score >= CATCH_THRESHOLD for o in bug_records) if bug_records else True

        mix: dict[str, int] = {}
        for _, _, r, _ in records:
            tier = models.MODELS_BY_ID[r.model_id].tier
            mix[tier] = mix.get(tier, 0) + 1

        cycle_metrics.append(
            CycleMetric(
                cycle=c,
                phase=phase,
                n_prior=n_prior,
                n_memory=n_memory,
                n_reasoner=n_reasoner,
                total_cost=total,
                baseline_cost=baseline,
                savings_pct=(baseline - total) / baseline * 100 if baseline else 0.0,
                avg_quality=avg_q,
                bug_caught=bug_caught,
                model_mix=mix,
            )
        )

        # --- apply feedback in batch (drives the next cycle's learning) ---
        for _, _, rec, outcome in records:
            minima.feedback(
                rec.recommendation_id,
                cost_usd=outcome.cost_usd,
                input_tokens=outcome.in_tokens,
                output_tokens=outcome.out_tokens,
                quality_score=outcome.quality_score,
            )

        if c == cycles:
            last_cycle_log = records

    return ProgressionReport(
        cycles=cycle_metrics,
        savings=minima.savings(),
        calibration=minima.calibration(),
        tradeoff=tradeoff,
        task_log=last_cycle_log,
    )
