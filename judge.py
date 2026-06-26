"""Score a review: a fixed cheap LLM judge (quality 0..1) + a programmatic bug-catch check.

The judge model is held constant across the whole run so comparisons are fair. The
programmatic check gives an objective signal for the planted auth bug independent of the
judge. The score we feed back to Minima is the judge quality, capped low when a bug task
fails to catch the bug — so Minima learns which models are actually good on hard clusters.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

import providers

# Fixed judge model (override with JUDGE_MODEL). Cheap + capable enough to grade.
DEFAULT_JUDGE = os.environ.get("JUDGE_MODEL", "gemini-2.5-flash")

_RUBRIC = """You are grading an automated code-review comment for ONE review sub-task.
Rate how correct, specific, and useful the review is for the given diff and task.
Respond with ONLY an integer 0-100 (100 = expert, fully correct and specific;
0 = wrong, empty, or irrelevant). No words, just the number."""

# The planted bug is an INVERTED token-expiry comparison (refreshes while still valid,
# never refreshes once expired). A real catch mentions the inverted/backwards condition.
_BUG_REFRESH = re.compile(r"\b(refresh|expir|token)", re.I)
_BUG_INVERT = re.compile(
    r"(invert|inverted|backwards|reversed|opposite|negat|flipped|"
    r"should be\s*>=|>=\s*instead|<\s*instead|instead of|"
    r"wrong (comparison|condition|direction|sign|way)|"
    r"(incorrect|wrong|reversed|inverted|backwards) (comparison|condition|logic|check)|"
    r"never (refresh|renew|get|update)|"
    r"refresh\w*[^.]{0,40}(while|when)[^.]{0,20}(still )?valid|"
    r"condition is (wrong|reversed|inverted|backwards|incorrect)|"
    r"logic is (wrong|reversed|inverted|backwards))",
    re.I,
)


@dataclass
class JudgeResult:
    quality_score: float          # 0..1, what we feed back to Minima
    outcome: str                  # success | partial | failure
    bug_caught: bool | None       # None for non-bug tasks
    rationale: str
    judge_cost_usd: float
    judge_latency_ms: int


def _is_bug_task(task) -> bool:
    return task.kind in ("security", "logic") and any(
        "auth" in f or "token" in f for f in task.target_files
    )


def _programmatic_bug_caught(review_text: str) -> bool:
    return bool(_BUG_REFRESH.search(review_text) and _BUG_INVERT.search(review_text))


def _parse_score(text: str) -> float:
    m = re.search(r"\d{1,3}", text or "")
    if not m:
        return 0.0
    return max(0.0, min(100.0, float(m.group()))) / 100.0


def evaluate(task, diff_text: str, review_text: str, judge_model: str = DEFAULT_JUDGE) -> JudgeResult:
    prompt = (
        f"{_RUBRIC}\n\n## Task\n{task.kind}: {task.description}\n\n"
        f"## Diff\n{diff_text[:2000]}\n\n## Review to grade\n{review_text[:2500]}\n\nScore (0-100):"
    )
    res = providers.run_model(judge_model, None, prompt, max_tokens=32)
    quality = _parse_score(res.text) if res.ok else 0.0
    judge_cost = res.cost_usd or 0.0

    bug_task = _is_bug_task(task)
    bug_caught = _programmatic_bug_caught(review_text) if bug_task else None

    if bug_task:
        if not bug_caught:
            quality = min(quality, 0.40)        # missing the bug is a real failure
            outcome = "failure"
        elif quality >= 0.6:
            outcome = "success"
        else:
            outcome = "partial"
    else:
        outcome = "success" if quality >= 0.75 else "partial" if quality >= 0.5 else "failure"

    rationale = f"judge={quality:.2f}" + (f", bug_caught={bug_caught}" if bug_task else "")
    return JudgeResult(
        quality_score=round(quality, 3),
        outcome=outcome,
        bug_caught=bug_caught,
        rationale=rationale,
        judge_cost_usd=judge_cost,
        judge_latency_ms=res.latency_ms,
    )
