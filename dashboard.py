"""Terminal dashboard for the Minima progression demo (stdlib only)."""

from __future__ import annotations

import models

_SPARK = "▁▂▃▄▅▆▇█"
_TIER_ORDER = ["cheap", "mid", "premium"]


def _sparkline(values: list[float], lo: float = 0.0, hi: float | None = None) -> str:
    hi = hi if hi is not None else (max(values) if values else 1.0)
    if hi <= lo:
        return _SPARK[0] * len(values)
    out = []
    for v in values:
        frac = max(0.0, min(1.0, (v - lo) / (hi - lo)))
        out.append(_SPARK[round(frac * (len(_SPARK) - 1))])
    return "".join(out)


def _mix_str(mix: dict) -> str:
    return " ".join(f"{t[0].upper()}{mix.get(t, 0)}" for t in _TIER_ORDER)


def _bar(pct: float, width: int = 24) -> str:
    fill = int(round(pct / 100 * width))
    return "█" * fill + "·" * (width - fill)


def render(report) -> str:
    L: list[str] = []
    add = L.append

    add("")
    add("═" * 78)
    add("  MINIMA · PR-Review Router — learning to route a multi-agent pipeline")
    add(f"  cost_quality_tradeoff = {report.tradeoff}/10        (offline simulation)")
    add("═" * 78)

    # --- per-cycle progression table ---
    add("")
    add("  PROGRESSION (one cycle = the same 3 PRs reviewed; Minima learns each round)")
    add("  " + "-" * 74)
    add(f"  {'Cyc':>3}  {'Phase':<10} {'basis(pri/mem)':<14} {'rsnr':>4} "
        f"{'models(C/M/P)':<14} {'cost$':>8} {'saved%':>7} {'qual':>5}  bug")
    add("  " + "-" * 74)
    for m in report.cycles:
        add(
            f"  {m.cycle:>3}  {m.phase:<10} {f'{m.n_prior}/{m.n_memory}':<14} "
            f"{m.n_reasoner:>4} {_mix_str(m.model_mix):<14} "
            f"{m.total_cost*100:>8.4f} {m.savings_pct:>6.1f}% {m.avg_quality:>5.2f}  "
            f"{'✓' if m.bug_caught else '✗ MISSED'}"
        )
    add("  " + "-" * 74)
    add("  (cost shown in cents; 'rsnr' = reasoner consultations; bug = planted auth bug)")

    # --- savings sparkline ---
    savings_series = [m.savings_pct for m in report.cycles]
    cost_series = [m.total_cost for m in report.cycles]
    add("")
    add("  REALIZED SAVINGS vs all-premium baseline, per cycle")
    add(f"    {_sparkline(savings_series, lo=0, hi=100)}   "
        f"{savings_series[0]:.0f}% → {savings_series[-1]:.0f}%")
    add("  COST per cycle (taller = costlier; shrinks as Minima matures)")
    add(f"    {_sparkline(cost_series, lo=0)}   "
        f"{cost_series[0]*100:.3f}¢ → {cost_series[-1]*100:.3f}¢")

    # --- final-cycle routing detail ---
    add("")
    add("  MATURE ROUTING — final cycle, per review sub-task")
    add("  " + "-" * 74)
    add(f"  {'PR':<25}{'review task':<12}{'cluster':<12}{'model':<18}{'basis':<7}")
    add("  " + "-" * 74)
    for (name, task, rec, outcome) in report.task_log:
        flag = ""
        if task.kind == "security":
            flag = " ← bug CAUGHT" if outcome.quality_score >= 0.85 else " ← bug MISSED"
        add(
            f"  {name:<25}{task.kind:<12}{task.cluster:<12}"
            f"{rec.model_id:<18}{rec.decision_basis:<7}{flag}"
        )
    add("  " + "-" * 74)

    # --- calibration ---
    add("")
    add("  CALIBRATION — prior belief vs realized quality (Minima now knows the truth)")
    add("  " + "-" * 74)
    add(f"  {'cluster':<12}{'model':<18}{'predicted':>10}{'realized':>10}{'n':>5}  drift")
    add("  " + "-" * 74)
    for row in report.calibration:
        add(
            f"  {row['cluster']:<12}{row['model_id']:<18}"
            f"{row['predicted_success']:>10.2f}{row['realized_quality']:>10.2f}"
            f"{row['samples']:>5}  {'⚠ drift' if row['drift'] else 'ok'}"
        )
    add("  " + "-" * 74)

    # --- bottom line ---
    s = report.savings
    final = report.cycles[-1]
    add("")
    add("  RESULT")
    add(f"    steady-state savings (mature cycle): {final.savings_pct:5.1f}%   "
        f"{_bar(final.savings_pct)}")
    add(f"    cumulative savings incl. learning  : {s['realized_savings_pct']:5.1f}%   "
        f"{_bar(s['realized_savings_pct'])}")
    add(f"    cumulative cost {s['realized_cost']*100:.2f}¢  vs all-premium {s['baseline_cost']*100:.2f}¢"
        f"   (feedback coverage {s['feedback_coverage']*100:.0f}%)")
    add(f"    bug caught in final cycle: {'YES ✓' if final.bug_caught else 'NO ✗'}  "
        f"(every cycle: {sum(1 for m in report.cycles if m.bug_caught)}/{len(report.cycles)})")
    add("")
    add("  Minima drove cost down by routing easy work to cheap models while keeping the")
    add("  hard, security-sensitive review on a capable model — savings up, quality held.")
    add("═" * 78)
    add("")
    return "\n".join(L)


def print_report(report) -> None:
    print(render(report))
