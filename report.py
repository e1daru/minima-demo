"""Render a live run as a self-contained HTML dashboard (inline SVG, no network) plus a
terminal summary. Also dumps raw run data to JSON."""

from __future__ import annotations

import datetime
import difflib
import html
import json
import os
from dataclasses import asdict, is_dataclass

_PALETTE = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#ca8a04", "#dc2626", "#475569"]
_SPARK = "▁▂▃▄▅▆▇█"


# --------------------------------------------------------------------------- #
# small chart helpers (inline SVG)
# --------------------------------------------------------------------------- #
def _color(key, mapping):
    if key not in mapping:
        mapping[key] = _PALETTE[len(mapping) % len(_PALETTE)]
    return mapping[key]


def _line_chart(title, series, ymax=None, width=540, height=200, fmt="{:.3f}"):
    pad = 42
    allv = [v for s in series for v in s["values"]] or [0]
    ymax = ymax if ymax is not None else max(allv) * 1.15 or 1.0
    ymax = ymax or 1.0
    n = max((len(s["values"]) for s in series), default=1)

    def X(i):
        return pad + (width - 2 * pad) * (i / max(1, n - 1))

    def Y(v):
        return height - pad - (height - 2 * pad) * (v / ymax)

    parts = [f'<svg width="{width}" height="{height}" class="chart">']
    parts.append(f'<text x="{width/2}" y="16" text-anchor="middle" class="ct">{html.escape(title)}</text>')
    # axes
    parts.append(f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" class="axis"/>')
    parts.append(f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" class="axis"/>')
    parts.append(f'<text x="{pad-6}" y="{pad+4}" text-anchor="end" class="tick">{fmt.format(ymax)}</text>')
    parts.append(f'<text x="{pad-6}" y="{height-pad}" text-anchor="end" class="tick">0</text>')
    for s in series:
        vals = s["values"]
        if not vals:
            continue
        if len(vals) == 1:
            parts.append(f'<circle cx="{X(0)}" cy="{Y(vals[0])}" r="3" fill="{s["color"]}"/>')
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        dash = ' stroke-dasharray="5,4"' if s.get("dashed") else ""
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{s["color"]}" stroke-width="2"{dash}/>')
    # legend
    lx = pad + 6
    for s in series:
        parts.append(f'<rect x="{lx}" y="{pad-8}" width="10" height="10" fill="{s["color"]}"/>')
        parts.append(f'<text x="{lx+14}" y="{pad+1}" class="leg">{html.escape(s["name"])}</text>')
        lx += 16 + 8 * len(s["name"]) + 14
    parts.append("</svg>")
    return "".join(parts)


def _stacked_bars(title, categories, series_keys, data, colors, width=540, height=200):
    """data[i] = {key: count}; one stacked bar per iteration."""
    pad = 42
    n = len(data) or 1
    maxtot = max((sum(d.values()) for d in data), default=1) or 1
    bw = (width - 2 * pad) / n * 0.7
    gap = (width - 2 * pad) / n

    def Y(v):
        return height - pad - (height - 2 * pad) * (v / maxtot)

    parts = [f'<svg width="{width}" height="{height}" class="chart">']
    parts.append(f'<text x="{width/2}" y="16" text-anchor="middle" class="ct">{html.escape(title)}</text>')
    parts.append(f'<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" class="axis"/>')
    for i, d in enumerate(data):
        x = pad + gap * i + (gap - bw) / 2
        y0 = height - pad
        for key in series_keys:
            c = d.get(key, 0)
            if not c:
                continue
            barh = (height - 2 * pad) * (c / maxtot)
            y0 -= barh
            parts.append(f'<rect x="{x:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{barh:.1f}" '
                         f'fill="{colors[key]}"><title>{html.escape(str(key))}: {c}</title></rect>')
    # legend
    lx = pad + 6
    for key in series_keys:
        parts.append(f'<rect x="{lx}" y="{pad-8}" width="10" height="10" fill="{colors[key]}"/>')
        label = str(key)
        parts.append(f'<text x="{lx+14}" y="{pad+1}" class="leg">{html.escape(label)}</text>')
        lx += 28 + 7 * len(label)
    parts.append("</svg>")
    return "".join(parts)


def _sparkline(values, lo=0.0, hi=None):
    hi = hi if hi is not None else (max(values) if values else 1.0)
    if hi <= lo:
        return _SPARK[0] * len(values)
    return "".join(_SPARK[round(max(0, min(1, (v - lo) / (hi - lo))) * (len(_SPARK) - 1))] for v in values)


# --------------------------------------------------------------------------- #
# headline numbers
# --------------------------------------------------------------------------- #
def _headline(report):
    base = report.baseline_totals
    mats = report.iter_metrics[-max(1, len(report.iter_metrics) // 3):]  # mature tail
    routed_cost = sum(m.total_cost for m in mats) / len(mats)
    routed_lat = sum(m.avg_latency_ms for m in mats) / len(mats)
    routed_succ = sum(m.success_rate for m in mats) / len(mats)
    routed_q = sum(m.avg_quality for m in mats) / len(mats)
    cost_saved = (base["total_cost"] - routed_cost) / base["total_cost"] * 100 if base["total_cost"] else 0
    faster = (base["avg_latency_ms"] - routed_lat) / base["avg_latency_ms"] * 100 if base["avg_latency_ms"] else 0
    return {
        "cost_saved_pct": cost_saved, "faster_pct": faster,
        "success_delta": (routed_succ - base["success_rate"]) * 100,
        "quality_delta": (routed_q - base["avg_quality"]),
        "routed_cost": routed_cost, "routed_latency": routed_lat,
        "routed_success": routed_succ,
        "bug_caught_mature": all(m.bug_caught for m in mats),
        "bug_caught_count": sum(1 for m in report.iter_metrics if m.bug_caught),
        "n_iters": len(report.iter_metrics),
    }


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def render_html(report) -> str:
    h = _headline(report)
    base = report.baseline_totals
    iters = report.iter_metrics
    xs = [m.iteration for m in iters]

    cost_chart = _line_chart("Cost per iteration ($, all tasks)", [
        {"name": "Minima routed", "color": "#16a34a", "values": [m.total_cost for m in iters]},
        {"name": f"baseline ({report.baseline_model_id})", "color": "#dc2626",
         "values": [base["total_cost"]] * len(iters), "dashed": True},
    ])
    sav = [(base["total_cost"] - m.total_cost) / base["total_cost"] * 100 if base["total_cost"] else 0 for m in iters]
    sav_chart = _line_chart("Cost savings vs baseline (%)",
                            [{"name": "savings %", "color": "#2563eb", "values": sav}],
                            ymax=100, fmt="{:.0f}")
    lat_chart = _line_chart("Latency per task (ms)", [
        {"name": "routed", "color": "#16a34a", "values": [m.avg_latency_ms for m in iters]},
        {"name": "baseline", "color": "#dc2626", "values": [base["avg_latency_ms"]] * len(iters), "dashed": True},
    ], fmt="{:.0f}")
    succ_chart = _line_chart("Success rate (routed vs baseline)", [
        {"name": "routed", "color": "#16a34a", "values": [m.success_rate * 100 for m in iters]},
        {"name": "baseline", "color": "#dc2626", "values": [base["success_rate"] * 100] * len(iters), "dashed": True},
    ], ymax=100, fmt="{:.0f}")

    model_colors, basis_colors = {}, {}
    model_keys = sorted({k for m in iters for k in m.model_mix})
    for k in model_keys:
        _color(k, model_colors)
    basis_keys = sorted({k for m in iters for k in m.basis_mix})
    for k in basis_keys:
        _color(k, basis_colors)
    mix_chart = _stacked_bars("Model mix per iteration", xs, model_keys,
                              [m.model_mix for m in iters], model_colors)
    basis_chart = _stacked_bars("Decision basis per iteration (prior → memory)", xs, basis_keys,
                                [m.basis_mix for m in iters], basis_colors)

    # side-by-side diff for the auth security review
    diff_html = _auth_diff(report)

    if h["bug_caught_mature"]:
        badge = f"✓ caught once mature ({h['bug_caught_count']}/{h['n_iters']} iters total)"
        badge_cls = "ok"
    else:
        badge = f"✗ caught {h['bug_caught_count']}/{h['n_iters']} iterations"
        badge_cls = "bad"

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Minima Live Demo</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}}
 .wrap{{max-width:1180px;margin:0 auto;padding:28px}}
 h1{{font-size:22px;margin:0 0 4px}} .sub{{color:#94a3b8;font-size:13px;margin-bottom:20px}}
 .cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:22px}}
 .card{{background:#1e293b;border-radius:12px;padding:16px 20px;min-width:150px;flex:1}}
 .card .big{{font-size:28px;font-weight:700}} .card .lbl{{color:#94a3b8;font-size:12px}}
 .green{{color:#4ade80}} .blue{{color:#60a5fa}} .amber{{color:#fbbf24}}
 .grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
 .chart{{background:#1e293b;border-radius:12px}} .ct{{fill:#e2e8f0;font-size:13px;font-weight:600}}
 .axis{{stroke:#475569;stroke-width:1}} .tick,.leg{{fill:#94a3b8;font-size:10px}}
 .badge{{display:inline-block;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600}}
 .badge.ok{{background:#064e3b;color:#6ee7b7}} .badge.bad{{background:#7f1d1d;color:#fca5a5}}
 table.diff{{font-family:ui-monospace,monospace;font-size:11px;border-collapse:collapse;width:100%;background:#0b1220}}
 table.diff td{{padding:1px 6px;white-space:pre-wrap;vertical-align:top}}
 .diff_header{{background:#1e293b}} .diff_next{{background:#1e293b}}
 .diff_add{{background:#064e3b}} .diff_chg{{background:#78350f}} .diff_sub{{background:#7f1d1d}}
 .panel{{background:#1e293b;border-radius:12px;padding:16px;margin-top:16px}}
 h2{{font-size:15px;margin:20px 0 8px}}
</style></head><body><div class="wrap">
 <h1>Minima — Live PR-Review Routing</h1>
 <div class="sub">namespace <code>{html.escape(report.namespace)}</code> ·
   {report.iterations} iterations · tradeoff {report.tradeoff} ·
   spend ${report.total_spend:.2f}{' · STOPPED EARLY (budget)' if report.stopped_early else ''}</div>

 <div class="cards">
   <div class="card"><div class="big green">{h['cost_saved_pct']:.0f}%</div><div class="lbl">cheaper than baseline<br>({report.baseline_model_id})</div></div>
   <div class="card"><div class="big blue">{h['faster_pct']:.0f}%</div><div class="lbl">faster (latency/task)</div></div>
   <div class="card"><div class="big amber">{h['success_delta']:+.0f} pts</div><div class="lbl">success rate vs baseline</div></div>
   <div class="card"><div class="lbl">planted auth bug</div><div style="margin-top:8px"><span class="badge {badge_cls}">{badge}</span></div></div>
 </div>

 <div class="grid">
   <div>{cost_chart}</div><div>{sav_chart}</div>
   <div>{lat_chart}</div><div>{succ_chart}</div>
   <div>{mix_chart}</div><div>{basis_chart}</div>
 </div>

 <h2>Same conclusion, cheaper model — auth security review</h2>
 <div class="panel">{diff_html}</div>
</div></body></html>"""


def _auth_diff(report):
    key = None
    for k in report.final_routed:
        if "auth" in k and k.endswith(":security"):
            key = k
            break
    if key is None or key not in report.baseline:
        return '<div class="sub">No auth security review captured (budget may have stopped the run).</div>'
    base_txt = report.baseline[key].review_text
    routed = report.final_routed[key]
    table = difflib.HtmlDiff(wrapcolumn=64).make_table(
        base_txt.splitlines(), routed.review_text.splitlines(),
        fromdesc=f"baseline · {report.baseline[key].model_id}",
        todesc=f"Minima routed · {routed.model_id}", context=False,
    )
    note = (f'<div class="sub">baseline caught bug: {report.baseline[key].bug_caught} · '
            f'routed caught bug: {routed.bug_caught} · routed model: '
            f'<b>{html.escape(routed.model_id)}</b></div>')
    return note + table


# --------------------------------------------------------------------------- #
# Terminal
# --------------------------------------------------------------------------- #
def render_terminal(report) -> str:
    h = _headline(report)
    base = report.baseline_totals
    L = ["", "═" * 76,
         "  MINIMA · LIVE PR-Review Routing",
         f"  namespace {report.namespace} · {report.iterations} iters · tradeoff {report.tradeoff}"
         f" · spend ${report.total_spend:.2f}" + (" · STOPPED EARLY" if report.stopped_early else ""),
         "═" * 76,
         f"  baseline: every task on {report.baseline_model_id}",
         f"    cost ${base['total_cost']:.4f} · latency {base['avg_latency_ms']:.0f}ms"
         f" · success {base['success_rate']*100:.0f}% · quality {base['avg_quality']:.2f}",
         "  " + "-" * 72,
         f"  {'it':>3} {'cost$':>8} {'save%':>6} {'lat ms':>7} {'succ%':>6} {'qual':>5}  basis  bug"]
    L.append("  " + "-" * 72)
    for m in report.iter_metrics:
        save = (base["total_cost"] - m.total_cost) / base["total_cost"] * 100 if base["total_cost"] else 0
        basis = ",".join(f"{k[:4]}{v}" for k, v in sorted(m.basis_mix.items()))
        L.append(f"  {m.iteration:>3} {m.total_cost:>8.4f} {save:>5.0f}% {m.avg_latency_ms:>7.0f}"
                 f" {m.success_rate*100:>5.0f}% {m.avg_quality:>5.2f}  {basis:<10} "
                 f"{'✓' if m.bug_caught else '✗'}")
    L.append("  " + "-" * 72)
    costs = [m.total_cost for m in report.iter_metrics]
    L.append(f"  cost trend  {_sparkline(costs, lo=0)}  (taller = costlier)")
    L += ["",
          f"  RESULT vs baseline:  {h['cost_saved_pct']:.0f}% cheaper · {h['faster_pct']:.0f}% faster"
          f" · success {h['success_delta']:+.0f} pts · quality {h['quality_delta']:+.2f}",
          f"  planted bug caught once mature: {'YES ✓' if h['bug_caught_mature'] else 'NO ✗'}"
          f"  · overall {h['bug_caught_count']}/{h['n_iters']} iters (cold start can miss before learning)",
          "═" * 76, ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# save
# --------------------------------------------------------------------------- #
def _to_jsonable(obj):
    if is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def save_report(report, outdir="out") -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    full = os.path.join(here, outdir)
    os.makedirs(full, exist_ok=True)
    html_path = os.path.join(full, "report.html")
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(render_html(report))
    with open(os.path.join(full, "run.json"), "w", encoding="utf-8") as fh:
        payload = _to_jsonable({
            "namespace": report.namespace, "iterations": report.iterations,
            "tradeoff": report.tradeoff, "baseline_model_id": report.baseline_model_id,
            "baseline_totals": report.baseline_totals, "total_spend": report.total_spend,
            "stopped_early": report.stopped_early,
            "iter_metrics": report.iter_metrics, "task_results": report.task_results,
            "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        })
        json.dump(payload, fh, indent=2)
    return html_path
