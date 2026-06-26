#!/usr/bin/env python3
"""Cheap live discovery against the hosted Minima REST API. No models are executed
(Minima only recommends), so spend is ~zero. Confirms keys, connectivity, the model
catalog, and one recommend+feedback round-trip before the real run.
"""

from __future__ import annotations

import json
import os

import envload  # noqa: F401 — loads .env
from minima_live import LiveMinima


def main() -> None:
    env = envload.require("MUBIT_API_KEY")
    base_url = os.environ.get("MINIMA_BASE_URL", "https://api.minima.sh")
    m = LiveMinima(base_url, env["MUBIT_API_KEY"], namespace="probe")

    print(f"base_url = {base_url}")
    try:
        print("health:", json.dumps(m.health())[:300])
    except Exception as exc:
        print("health() FAILED:", exc)

    try:
        cat = m.models()
        provs = sorted({c.get("provider", "?") for c in cat})
        print(f"\ncatalog: {len(cat)} models · providers: {provs}")
        for c in cat[:8]:
            print(f"  {c.get('model_id'):<34} {c.get('provider'):<12} "
                  f"in${c.get('input_cost_per_mtok')}/Mtok out${c.get('output_cost_per_mtok')}/Mtok")
    except Exception as exc:
        print("models() FAILED:", exc)

    keys = {"anthropic": "ANTHROPIC_API_KEY", "google": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
    have = [p for p, k in keys.items() if os.environ.get(k) or (p == "google" and os.environ.get("GOOGLE_API_KEY"))]
    print(f"\nprovider keys present: {have}")

    try:
        rec = m.recommend(
            task="security review: audit token refresh logic for vulnerabilities",
            task_type="code", difficulty="hard", tradeoff=5.0, providers=have or None,
        )
        print(f"\nrecommend -> model={rec.model_id} provider={rec.provider} "
              f"basis={rec.decision_basis} pred_success={rec.predicted_success} "
              f"est_cost=${rec.predicted_cost_usd} est_latency={rec.est_latency_ms}ms")
        ranked = rec.raw.get("ranked", [])[:3]
        for r in ranked:
            print(f"   ranked: {r.get('model_id'):<30} score={r.get('score'):.3f} "
                  f"pred={r.get('predicted_success'):.2f} ${r.get('est_cost_usd'):.5f}")
        fb = m.feedback(rec, outcome="success", quality_score=0.9, input_tokens=500,
                        output_tokens=300, actual_cost_usd=0.01, latency_ms=1200,
                        idempotency_key="probe-1")
        print("feedback accepted:", fb.get("accepted"))
    except Exception as exc:
        import traceback
        print("recommend/feedback FAILED:", exc)
        traceback.print_exc()

    m.close()


if __name__ == "__main__":
    main()
