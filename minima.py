"""SimulatedMinima — an offline, deterministic model of the Minima router.

Minima only *recommends*: you call recommend(), run the model yourself, then report
the outcome via feedback(). Over many feedback cycles it moves through three phases —
cold start (decision_basis='prior', the reasoner fires often), warming up (memory
accumulates, cost basis climbs estimate->observed->rescaled), and mature
(decision_basis='memory', mostly empirical, cheapest-model-that-meets-threshold).

This class is API-shaped like the real service (recommend / feedback / savings /
calibration) so a real Minima client could replace it without touching the pipeline.

Honesty note: Minima does NOT see models.ground_truth_quality. It starts from capability
priors and *learns* the realized quality of each (cluster, model) purely from feedback.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field

from models import MODELS, MODELS_BY_ID, TIER_RANK, TOKENS_PRIOR, estimate_cost

DENSE = 3                 # cluster observations needed before a cluster is "mature"
EXPLORE_MARGIN = 0.04     # how far below threshold a prior may sit and still be worth probing
_RANK_TO_TIER = {1: "cheap", 2: "mid", 3: "premium"}


def prior_success(difficulty: str, tier: str) -> float:
    """Capability prior: what Minima believes before it has data. Capability-ordered,
    deliberately compressed/uncertain — the real numbers must be learned."""
    from models import DIFFICULTY_RANK

    gap = TIER_RANK[tier] - DIFFICULTY_RANK[difficulty]
    if gap >= 0:
        return 0.85
    if gap == -1:
        return 0.70
    return 0.45


@dataclass
class Recommendation:
    recommendation_id: str
    model_id: str
    task_cluster: str
    decision_basis: str          # prior | memory
    cost_basis: str              # estimate | observed | rescaled
    predicted_success: float
    reasoner_fired: bool
    reason: str


@dataclass
class _Stat:
    count: int = 0
    quality: list[float] = field(default_factory=list)
    cost: list[float] = field(default_factory=list)
    in_tok: list[int] = field(default_factory=list)
    out_tok: list[int] = field(default_factory=list)
    prior_used: float = 0.0       # what Minima predicted on first contact (for calibration)

    @property
    def mean_quality(self) -> float:
        return statistics.fmean(self.quality) if self.quality else 0.0

    def median_tokens(self) -> tuple[int, int] | None:
        if not self.in_tok:
            return None
        return int(statistics.median(self.in_tok)), int(statistics.median(self.out_tok))


class SimulatedMinima:
    def __init__(self) -> None:
        self.memory: dict[tuple[str, str], _Stat] = {}
        self._pending: dict[str, tuple[str, str]] = {}   # rec_id -> (cluster, model_id)
        self._counter = 0
        self._n_recommend = 0
        self._n_feedback = 0

    # --- internals ----------------------------------------------------------
    def _threshold(self, tradeoff: int) -> float:
        """cost_quality_tradeoff (0..10) -> quality threshold (0.55..0.95)."""
        return 0.55 + 0.04 * max(0, min(10, tradeoff))

    def _stat(self, cluster: str, model_id: str) -> _Stat | None:
        return self.memory.get((cluster, model_id))

    def _known(self, cluster: str, m) -> bool:
        st = self._stat(cluster, m.model_id)
        return bool(st and st.count > 0)

    def _estimate(self, cluster: str, m, difficulty: str) -> float:
        st = self._stat(cluster, m.model_id)
        if st and st.count > 0:
            return st.mean_quality
        return prior_success(difficulty, m.tier)

    def _cluster_obs(self, cluster: str) -> int:
        return sum(st.count for (c, _), st in self.memory.items() if c == cluster)

    def _est_cost(self, cluster: str, m) -> float:
        st = self._stat(cluster, m.model_id)
        toks = st.median_tokens() if st else None
        in_tok, out_tok = toks if toks else TOKENS_PRIOR
        return estimate_cost(m.model_id, in_tok, out_tok)

    # --- public API (mirrors the real service) -----------------------------
    def recommend(self, task, cost_quality_tradeoff: int = 5) -> Recommendation:
        cluster = task.cluster
        diff = task.difficulty
        thr = self._threshold(cost_quality_tradeoff)

        # Capability floor: high-risk (hard) clusters never drop below premium. Minima
        # will not trade quality for cost where the downside is a correctness/security
        # failure — equivalent to a capability constraint on that cluster.
        floor = TIER_RANK["premium"] if diff == "hard" else TIER_RANK["cheap"]
        candidates = sorted(
            [m for m in MODELS if TIER_RANK[m.tier] >= floor],
            key=lambda m: self._est_cost(cluster, m),
        )

        cluster_obs = self._cluster_obs(cluster)
        known_acceptable = [
            m for m in candidates if self._known(cluster, m) and self._estimate(cluster, m, diff) >= thr
        ]

        reasoner_fired = False
        if not known_acceptable:
            # Nothing confirmed yet -> be conservative, pick the most capable allowed model.
            chosen = max(candidates, key=lambda m: TIER_RANK[m.tier])
            basis = "prior" if cluster_obs == 0 else "memory"
            reasoner_fired = cluster_obs == 0          # thin evidence -> consult the reasoner
            reason = (
                "cold start: no outcome history; capability priors + reasoner -> stay conservative"
                if cluster_obs == 0
                else "no cheaper tier confirmed acceptable yet; holding most-capable model"
            )
        else:
            # We have a confirmed acceptable model: exploit the cheapest, but probe ONE
            # tier cheaper when its prior says it might also clear the bar.
            cheapest_known = known_acceptable[0]
            chosen = cheapest_known
            basis = "memory"
            reason = f"empirical: cheapest model meeting quality>= {thr:.2f}"
            target_rank = TIER_RANK[cheapest_known.tier] - 1
            if target_rank >= floor:
                target_tier = _RANK_TO_TIER[target_rank]
                tier_models = sorted(
                    [m for m in candidates if m.tier == target_tier],
                    key=lambda m: self._est_cost(cluster, m),
                )
                probe = tier_models[0] if tier_models else None
                if (
                    probe is not None
                    and not self._known(cluster, probe)
                    and prior_success(diff, target_tier) >= thr - EXPLORE_MARGIN
                ):
                    chosen = probe
                    reason = f"probing cheaper tier '{target_tier}' (prior promising) to confirm savings"

        predicted = self._estimate(cluster, chosen, diff)
        if cluster_obs == 0:
            cost_basis = "estimate"
        elif cluster_obs >= DENSE:
            cost_basis = "rescaled"
        else:
            cost_basis = "observed"

        self._counter += 1
        rec_id = f"rec_{self._counter:04d}"
        self._pending[rec_id] = (cluster, chosen.model_id)
        self._n_recommend += 1

        # Record the first prediction for this (cluster, model) for calibration.
        st = self.memory.setdefault((cluster, chosen.model_id), _Stat())
        if st.count == 0 and st.prior_used == 0.0:
            st.prior_used = predicted

        return Recommendation(
            recommendation_id=rec_id,
            model_id=chosen.model_id,
            task_cluster=cluster,
            decision_basis=basis,
            cost_basis=cost_basis,
            predicted_success=predicted,
            reasoner_fired=reasoner_fired,
            reason=reason,
        )

    def feedback(
        self,
        recommendation_id: str,
        cost_usd: float,
        input_tokens: int,
        output_tokens: int,
        quality_score: float,
    ) -> None:
        cluster, model_id = self._pending.pop(recommendation_id)
        st = self.memory.setdefault((cluster, model_id), _Stat())
        st.count += 1
        st.quality.append(quality_score)
        st.cost.append(cost_usd)
        st.in_tok.append(input_tokens)
        st.out_tok.append(output_tokens)
        self._n_feedback += 1

    def savings(self) -> dict:
        """Realized savings vs an all-premium baseline + feedback coverage."""
        from models import MODELS as _M

        premium_id = max(_M, key=lambda m: TIER_RANK[m.tier]).model_id
        realized = baseline = 0.0
        for (cluster, model_id), st in self.memory.items():
            if not st.cost:
                continue
            realized += sum(st.cost)
            # Baseline = the same calls priced on the premium model, per-call (exact).
            for it, ot in zip(st.in_tok, st.out_tok):
                baseline += estimate_cost(premium_id, it, ot)
        pct = (baseline - realized) / baseline * 100 if baseline else 0.0
        coverage = self._n_feedback / self._n_recommend if self._n_recommend else 0.0
        return {
            "realized_cost": realized,
            "baseline_cost": baseline,
            "realized_savings_pct": pct,
            "feedback_coverage": coverage,
        }

    def calibration(self) -> list[dict]:
        """Per (cluster, model): predicted (initial prior) vs realized mean quality."""
        rows = []
        for (cluster, model_id), st in sorted(self.memory.items()):
            if not st.quality:
                continue
            realized = st.mean_quality
            predicted = st.prior_used
            rows.append(
                {
                    "cluster": cluster,
                    "model_id": model_id,
                    "predicted_success": predicted,
                    "realized_quality": realized,
                    "samples": st.count,
                    "drift": abs(predicted - realized) > 0.15,
                }
            )
        return rows
