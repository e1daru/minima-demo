"""Live orchestration: real Minima recommendations driving real model calls, measured.

Flow: fresh namespace -> baseline pass (top model, once per task) -> N learning iterations
(recommend -> execute -> judge -> feedback) with a hard spend cap. Tasks within an iteration
run concurrently; iterations are sequential so Minima's learning carries forward.
"""

from __future__ import annotations

import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import envload  # noqa: F401 — loads .env
import judge
import pricing
import providers
from decompose import decompose
from minima_live import LiveMinima
from simulation import DEFAULT_STREAM, load_diff

REVIEW_MAX_TOKENS = 700

# Map our review-kinds to valid Minima TaskType enum values (minima.schemas.common.TaskType).
TASK_TYPE_MAP = {
    "summary": "summarization",
    "style": "code",
    "tests": "code",
    "logic": "code",
    "security": "code",
    "architecture": "reasoning",
}


# --------------------------------------------------------------------------- #
# Budget guard
# --------------------------------------------------------------------------- #
class Budget:
    def __init__(self, cap_usd: float):
        self.cap = cap_usd
        self.spent = 0.0
        self.reserved = 0.0
        self.stopped = False
        self._lock = threading.Lock()

    def reserve(self, est: float) -> bool:
        with self._lock:
            if self.spent + self.reserved + est > self.cap:
                self.stopped = True
                return False
            self.reserved += est
            return True

    def commit(self, est: float, actual: float) -> None:
        with self._lock:
            self.reserved = max(0.0, self.reserved - est)
            self.spent += max(0.0, actual)

    @property
    def total(self) -> float:
        return self.spent


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class TaskResult:
    iteration: int
    pr: str
    kind: str
    cluster: str
    model_id: str
    provider: str
    decision_basis: str | None
    in_tokens: int
    out_tokens: int
    latency_ms: int
    cost_usd: float
    quality: float
    outcome: str
    bug_caught: bool | None
    review_text: str
    ok: bool


@dataclass
class BaselineResult:
    pr: str
    kind: str
    cluster: str
    model_id: str
    latency_ms: int
    cost_usd: float
    quality: float
    outcome: str
    bug_caught: bool | None
    review_text: str


@dataclass
class IterationMetric:
    iteration: int
    n_tasks: int
    total_cost: float
    avg_latency_ms: float
    success_rate: float
    avg_quality: float
    bug_caught: bool
    model_mix: dict = field(default_factory=dict)
    basis_mix: dict = field(default_factory=dict)


@dataclass
class RunReport:
    namespace: str
    iterations: int
    tradeoff: float
    baseline_model_id: str
    baseline: dict
    baseline_totals: dict
    iter_metrics: list
    task_results: list
    final_routed: dict
    total_spend: float
    stopped_early: bool
    savings_raw: object
    calibration_raw: object


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def available_providers() -> list[str]:
    provs = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        provs.append("anthropic")
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        provs.append("google")
    if os.environ.get("OPENAI_API_KEY"):
        provs.append("openai")
    return provs


def _review_prompt(task, diff_text: str) -> str:
    return (
        "You are a senior software engineer performing a focused code review.\n"
        f"Review focus: {task.kind} — {task.description}\n\n"
        "Be specific and concise. If you find a bug, state exactly what is wrong and why.\n\n"
        f"PR diff:\n```diff\n{diff_text}\n```\n\nYour {task.kind} review:"
    )


class LivePipeline:
    def __init__(self, iterations, tradeoff, max_spend, namespace=None, baseline_model_id=None,
                 stream=None, workers=4):
        self.iterations = iterations
        self.tradeoff = tradeoff
        self.budget = Budget(max_spend)
        self.namespace = namespace or f"pr-demo-{uuid.uuid4().hex[:8]}"
        self.workers = workers
        self.stream = stream or DEFAULT_STREAM

        env = envload.require("MUBIT_API_KEY")
        base_url = os.environ.get("MINIMA_BASE_URL", "https://api.minima.sh")
        self.minima = LiveMinima(base_url, env["MUBIT_API_KEY"], self.namespace)
        self.providers = available_providers()

        # Pull the live catalog once: drives pricing + baseline selection.
        try:
            self.catalog = self.minima.models()
        except Exception:
            self.catalog = []
        pricing.merge_catalog({
            m["model_id"]: (m["input_cost_per_mtok"], m["output_cost_per_mtok"])
            for m in self.catalog
            if m.get("model_id") and m.get("input_cost_per_mtok") is not None
        })
        self.baseline_model_id, self.baseline_provider = self._pick_baseline(baseline_model_id)

        # Build the task list once.
        self.diffs = {name: load_diff(name) for name in self.stream}
        self.tasks = []  # (pr_name, ReviewTask)
        for name in self.stream:
            for t in decompose(self.diffs[name]):
                self.tasks.append((name, t))

    def _pick_baseline(self, override):
        if override:
            return override, providers.infer_provider(override)
        if os.environ.get("BASELINE_MODEL"):
            mid = os.environ["BASELINE_MODEL"]
            return mid, providers.infer_provider(mid)
        # Most expensive catalog model (by output price) whose provider we can execute.
        best, best_price = None, -1.0
        for m in self.catalog:
            prov = providers.normalize_provider(m.get("provider", ""))
            out_price = m.get("output_cost_per_mtok") or 0.0
            if prov in self.providers and out_price > best_price:
                best, best_price = m, out_price
        if best:
            return best["model_id"], providers.normalize_provider(best["provider"])
        # Fallback if the catalog was unavailable.
        if "anthropic" in self.providers:
            return "claude-opus-4-1", "anthropic"
        if "google" in self.providers:
            return "gemini-2.5-pro", "google"
        return "gpt-4o", "openai"

    # --- execution helpers ---
    def _execute_and_judge(self, model_id, provider, task, diff_text):
        """Run one model on a task, judge it. Returns (exec_result, judge_result) or (None, None)
        if the budget guard blocked it."""
        if not self.budget.reserve(0.10):
            return None, None
        exec_res = providers.run_model(model_id, provider, _review_prompt(task, diff_text),
                                       max_tokens=REVIEW_MAX_TOKENS)
        self.budget.commit(0.10, exec_res.cost_usd or 0.0)

        if not exec_res.ok:
            return exec_res, None

        self.budget.reserve(0.01)
        jr = judge.evaluate(task, diff_text, exec_res.text)
        self.budget.commit(0.01, jr.judge_cost_usd)
        return exec_res, jr

    # --- baseline (once per task) ---
    def run_baseline(self) -> dict:
        results = {}

        def work(item):
            name, task = item
            exec_res, jr = self._execute_and_judge(
                self.baseline_model_id, self.baseline_provider, task, self.diffs[name]
            )
            if exec_res is None or not exec_res.ok or jr is None:
                return None
            return BaselineResult(
                pr=name, kind=task.kind, cluster=task.cluster,
                model_id=self.baseline_model_id, latency_ms=exec_res.latency_ms,
                cost_usd=exec_res.cost_usd or 0.0, quality=jr.quality_score,
                outcome=jr.outcome, bug_caught=jr.bug_caught, review_text=exec_res.text,
            )

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            for item, res in zip(self.tasks, ex.map(work, self.tasks)):
                if res is not None:
                    results[f"{item[0]}:{item[1].kind}"] = res
        return results

    # --- one learning iteration ---
    def run_iteration(self, i: int) -> list:
        def work(item):
            name, task = item
            if self.budget.stopped:
                return None
            try:
                rec = self.minima.recommend(
                    task=f"{task.kind} review: {task.description} (files: {','.join(task.target_files)})",
                    task_type=TASK_TYPE_MAP.get(task.kind, "code"),
                    difficulty=task.difficulty, tradeoff=self.tradeoff, providers=self.providers,
                    baseline_model_id=self.baseline_model_id,
                )
            except Exception as exc:  # noqa: BLE001
                return TaskResult(i, name, task.kind, task.cluster, "RECOMMEND_ERROR", "",
                                  None, 0, 0, 0, 0.0, 0.0, "failure", None, f"{exc}", False)

            provider = rec.provider or providers.infer_provider(rec.model_id)
            exec_res, jr = self._execute_and_judge(rec.model_id, provider, task, self.diffs[name])
            if exec_res is None:
                return None  # budget blocked
            if not exec_res.ok or jr is None:
                return TaskResult(i, name, task.kind, task.cluster, rec.model_id, provider,
                                  rec.decision_basis, exec_res.in_tokens, exec_res.out_tokens,
                                  exec_res.latency_ms, exec_res.cost_usd or 0.0, 0.0, "failure",
                                  None, exec_res.error or "", False)

            # Report the outcome back to Minima — this is what makes it learn.
            try:
                self.minima.feedback(
                    rec, outcome=jr.outcome, quality_score=jr.quality_score,
                    input_tokens=exec_res.in_tokens, output_tokens=exec_res.out_tokens,
                    actual_cost_usd=exec_res.cost_usd, latency_ms=exec_res.latency_ms,
                    idempotency_key=f"{self.namespace}:{i}:{name}:{task.kind}",
                )
            except Exception:
                pass

            return TaskResult(i, name, task.kind, task.cluster, rec.model_id, provider,
                              rec.decision_basis, exec_res.in_tokens, exec_res.out_tokens,
                              exec_res.latency_ms, exec_res.cost_usd or 0.0, jr.quality_score,
                              jr.outcome, jr.bug_caught, exec_res.text, True)

        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return [r for r in ex.map(work, self.tasks) if r is not None]

    # --- full run ---
    def run(self) -> RunReport:
        baseline = self.run_baseline()
        baseline_totals = _totals(list(baseline.values()))

        all_results, iter_metrics, final_routed = [], [], {}
        for i in range(1, self.iterations + 1):
            results = self.run_iteration(i)
            all_results.extend(results)
            iter_metrics.append(_iteration_metric(i, results))
            for r in results:
                if r.ok:
                    final_routed[f"{r.pr}:{r.kind}"] = r
            if self.budget.stopped:
                break

        self.minima.close()
        return RunReport(
            namespace=self.namespace, iterations=len(iter_metrics), tradeoff=self.tradeoff,
            baseline_model_id=self.baseline_model_id, baseline=baseline,
            baseline_totals=baseline_totals, iter_metrics=iter_metrics, task_results=all_results,
            final_routed=final_routed, total_spend=self.budget.total,
            stopped_early=self.budget.stopped, savings_raw=self.minima.savings(),
            calibration_raw=self.minima.calibration(),
        )


# --------------------------------------------------------------------------- #
# Metric helpers
# --------------------------------------------------------------------------- #
def _totals(results: list) -> dict:
    if not results:
        return {"total_cost": 0.0, "avg_latency_ms": 0.0, "success_rate": 0.0,
                "avg_quality": 0.0, "n": 0}
    n = len(results)
    return {
        "total_cost": sum(r.cost_usd for r in results),
        "avg_latency_ms": sum(r.latency_ms for r in results) / n,
        "success_rate": sum(1 for r in results if r.outcome == "success") / n,
        "avg_quality": sum(r.quality for r in results) / n,
        "n": n,
    }


def _iteration_metric(i: int, results: list) -> IterationMetric:
    ok = [r for r in results if r.ok] or results
    n = len(ok) or 1
    mix, basis = {}, {}
    for r in results:
        mix[r.model_id] = mix.get(r.model_id, 0) + 1
        b = r.decision_basis or "unknown"
        basis[b] = basis.get(b, 0) + 1
    bug = [r for r in results if r.kind == "security"]
    return IterationMetric(
        iteration=i, n_tasks=len(results),
        total_cost=sum(r.cost_usd for r in results),
        avg_latency_ms=sum(r.latency_ms for r in ok) / n,
        success_rate=sum(1 for r in results if r.outcome == "success") / len(results) if results else 0.0,
        avg_quality=sum(r.quality for r in ok) / n,
        bug_caught=all(bool(r.bug_caught) for r in bug) if bug else True,
        model_mix=mix, basis_mix=basis,
    )
