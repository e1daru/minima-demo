#!/usr/bin/env python3
"""Minima PR-review router demo — entry point.

LIVE (default): real Minima recommendations driving real model calls, measured against a
fixed top-model baseline, visualized in out/report.html + terminal.

    python run.py                                   # 20 iterations, tradeoff 5, $40 cap
    python run.py --iterations 8 --max-spend 15     # shorter / cheaper run
    python run.py --tradeoff 8                       # quality-first
    python run.py --baseline-model claude-opus-4-1   # override baseline
    python run.py --diff auth_token_refresh.diff     # subset of PRs

OFFLINE (no keys, deterministic simulation):

    python run.py --offline
    python run.py --offline --cycles 10 --tradeoff 1
"""

from __future__ import annotations

import argparse
import webbrowser


def _run_offline(args) -> None:
    from dashboard import print_report
    from simulation import DEFAULT_STREAM, run_progression

    stream = args.diff if args.diff else DEFAULT_STREAM
    report = run_progression(cycles=args.cycles, tradeoff=args.tradeoff, stream=stream)
    print_report(report)


def _run_live(args) -> None:
    from live_pipeline import LivePipeline
    from report import render_terminal, save_report
    from simulation import DEFAULT_STREAM

    stream = args.diff if args.diff else DEFAULT_STREAM
    pipe = LivePipeline(
        iterations=args.iterations,
        tradeoff=args.tradeoff,
        max_spend=args.max_spend,
        namespace=args.namespace,
        baseline_model_id=args.baseline_model,
        stream=stream,
        workers=args.workers,
    )
    print(f"Live run · namespace={pipe.namespace} · baseline={pipe.baseline_model_id} · "
          f"providers={pipe.providers} · cap=${args.max_spend}")
    report = pipe.run()
    print(render_terminal(report))
    path = save_report(report)
    print(f"  HTML report: {path}")
    try:
        webbrowser.open(f"file://{path}")
    except Exception:
        pass


def main() -> None:
    p = argparse.ArgumentParser(description="Minima PR-review router demo (live or offline).")
    p.add_argument("--offline", action="store_true", help="run the deterministic simulation (no keys)")
    # live
    p.add_argument("--iterations", type=int, default=20, help="live: learning iterations (default 20)")
    p.add_argument("--max-spend", type=float, default=40.0, help="live: hard USD spend cap (default 40)")
    p.add_argument("--namespace", help="live: Minima namespace (default: fresh per run)")
    p.add_argument("--baseline-model", help="live: model_id for the fixed baseline (default: catalog top)")
    p.add_argument("--workers", type=int, default=4, help="live: concurrent tasks per iteration")
    # shared / offline
    p.add_argument("--tradeoff", type=float, default=5.0, help="cost_quality_tradeoff 0..10 (default 5)")
    p.add_argument("--cycles", type=int, default=6, help="offline: number of cycles (default 6)")
    p.add_argument("--diff", action="append", help="diff filename(s) to include (repeatable)")
    args = p.parse_args()

    if args.offline:
        args.tradeoff = int(args.tradeoff)
        _run_offline(args)
    else:
        _run_live(args)


if __name__ == "__main__":
    main()
