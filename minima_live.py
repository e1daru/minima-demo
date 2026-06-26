"""Live Minima client — talks to the hosted Minima REST API (api.minima.sh) directly.

The documented `minima_client` wrapper is not in the installed packages (`minima-cli` ships
the server; `mubit` is the memory SDK). So we call the REST endpoints the server defines —
`/v1/recommend`, `/v1/feedback`, `/v1/models`, `/v1/savings`, `/v1/calibration` — with
`Authorization: Bearer <MUBIT_API_KEY>`. Payload/response field names mirror
minima.schemas.{recommend,feedback,common,models_catalog}.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass
class Rec:
    model_id: str
    provider: str | None
    recommendation_id: str
    decision_basis: str | None
    predicted_cost_usd: float | None
    predicted_success: float | None
    est_latency_ms: float | None
    raw: dict


class LiveMinima:
    def __init__(self, base_url: str, api_key: str, namespace: str, timeout: float = 45.0):
        self.namespace = namespace
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=timeout,
        )

    # --- core loop ---------------------------------------------------------
    def recommend(self, *, task, task_type, difficulty, tradeoff, providers=None,
                  baseline_model_id=None, expected_in=None, expected_out=None) -> Rec:
        task_obj = {"task": task}
        if task_type:
            task_obj["task_type"] = task_type
        if difficulty:
            task_obj["difficulty"] = difficulty
        if expected_in is not None:
            task_obj["expected_input_tokens"] = expected_in
        if expected_out is not None:
            task_obj["expected_output_tokens"] = expected_out

        payload = {
            "task": task_obj,
            "cost_quality_tradeoff": float(tradeoff),
            "constraints": {"allowed_providers": providers} if providers else {},
            "namespace": self.namespace,
            "allow_llm_escalation": True,
            "explain": True,
        }
        if baseline_model_id:
            payload["baseline_model_id"] = baseline_model_id

        resp = self._http.post("/v1/recommend", json=payload)
        resp.raise_for_status()
        data = resp.json()
        rm = data["recommended_model"]
        return Rec(
            model_id=rm["model_id"],
            provider=rm.get("provider"),
            recommendation_id=data["recommendation_id"],
            decision_basis=data.get("decision_basis") or rm.get("decision_basis"),
            predicted_cost_usd=rm.get("est_cost_usd"),
            predicted_success=rm.get("predicted_success"),
            est_latency_ms=rm.get("est_latency_ms"),
            raw=data,
        )

    def feedback(self, rec: Rec, *, outcome, quality_score, input_tokens, output_tokens,
                 actual_cost_usd, latency_ms, idempotency_key=None, notes=None):
        payload = {
            "recommendation_id": rec.recommendation_id,
            "chosen_model_id": rec.model_id,
            "outcome": outcome,
            "quality_score": quality_score,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "actual_cost_usd": actual_cost_usd,
            "latency_ms": latency_ms,
            "idempotency_key": idempotency_key,
            "notes": notes,
        }
        resp = self._http.post("/v1/feedback", json=payload)
        resp.raise_for_status()
        return resp.json()

    # --- metadata / metrics ------------------------------------------------
    def health(self):
        r = self._http.get("/v1/health")
        r.raise_for_status()
        return r.json()

    def models(self) -> list[dict]:
        r = self._http.get("/v1/models")
        r.raise_for_status()
        return r.json().get("models", [])

    def catalog_pricing(self) -> dict:
        out: dict[str, tuple[float, float]] = {}
        try:
            for m in self.models():
                mid = m.get("model_id")
                pin = m.get("input_cost_per_mtok")
                pout = m.get("output_cost_per_mtok")
                if mid and pin is not None and pout is not None:
                    out[mid] = (float(pin), float(pout))
        except Exception:
            pass
        return out

    def savings(self):
        try:
            r = self._http.get("/v1/savings", params={"namespace": self.namespace, "days": 1})
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def calibration(self):
        try:
            r = self._http.get("/v1/calibration", params={"namespace": self.namespace})
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def close(self):
        try:
            self._http.close()
        except Exception:
            pass
