"""Execute a model on its real provider SDK and return text + tokens + latency + cost.

Minima recommends a `(provider, model_id)`; this module runs it. SDK clients are created
lazily and cached so importing the module never requires keys. Failures are returned as
`ExecResult(ok=False, ...)` so the pipeline records a failure and keeps going.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import pricing

_clients: dict[str, object] = {}


@dataclass
class ExecResult:
    ok: bool
    text: str
    in_tokens: int
    out_tokens: int
    latency_ms: int
    cost_usd: float | None
    model_id: str
    provider: str
    error: str | None = None


def normalize_provider(provider: str) -> str:
    p = (provider or "").lower()
    if "anthropic" in p or "claude" in p:
        return "anthropic"
    if "google" in p or "gemini" in p or "vertex" in p:
        return "google"
    if "openai" in p or "gpt" in p or p in {"codex", "azure"}:
        return "openai"
    return p


def infer_provider(model_id: str) -> str:
    mid = (model_id or "").lower()
    if "claude" in mid:
        return "anthropic"
    if "gemini" in mid:
        return "google"
    if "gpt" in mid or mid.startswith(("o1", "o3", "o4")):
        return "openai"
    return "openai"


# --- lazy client builders ---------------------------------------------------
def _anthropic():
    if "anthropic" not in _clients:
        from anthropic import Anthropic

        _clients["anthropic"] = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _clients["anthropic"]


def _openai():
    if "openai" not in _clients:
        from openai import OpenAI

        _clients["openai"] = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    return _clients["openai"]


def _google():
    if "google" not in _clients:
        from google import genai

        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        _clients["google"] = genai.Client(api_key=key)
    return _clients["google"]


# --- per-provider calls -----------------------------------------------------
def _call_anthropic(model_id: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    resp = _anthropic().messages.create(
        model=model_id,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(getattr(b, "text", "") for b in resp.content)
    return text, resp.usage.input_tokens, resp.usage.output_tokens


def _call_openai(model_id: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    client = _openai()
    msgs = [{"role": "user", "content": prompt}]
    try:
        resp = client.chat.completions.create(model=model_id, messages=msgs, max_tokens=max_tokens)
    except Exception:
        # reasoning models reject `max_tokens` / temperature — retry with the newer arg
        resp = client.chat.completions.create(
            model=model_id, messages=msgs, max_completion_tokens=max_tokens
        )
    text = resp.choices[0].message.content or ""
    u = resp.usage
    return text, u.prompt_tokens, u.completion_tokens


def _call_google(model_id: str, prompt: str, max_tokens: int) -> tuple[str, int, int]:
    from google.genai import types

    client = _google()
    # Disable "thinking": Gemini 2.5+ flash models otherwise spend the output budget on
    # hidden reasoning and can return empty visible text. Keeps cost/latency predictable.
    try:
        cfg = types.GenerateContentConfig(
            max_output_tokens=max_tokens,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        resp = client.models.generate_content(model=model_id, contents=prompt, config=cfg)
    except Exception:
        # Some models reject thinking_config — fall back to a generous plain budget.
        resp = client.models.generate_content(
            model=model_id, contents=prompt,
            config=types.GenerateContentConfig(max_output_tokens=max(max_tokens, 256)),
        )
    try:
        text = resp.text or ""
    except Exception:
        text = ""
    um = getattr(resp, "usage_metadata", None)
    in_tok = getattr(um, "prompt_token_count", 0) or 0
    out_tok = getattr(um, "candidates_token_count", 0) or 0
    return text, in_tok, out_tok


_DISPATCH = {"anthropic": _call_anthropic, "openai": _call_openai, "google": _call_google}


def run_model(
    model_id: str,
    provider: str | None,
    prompt: str,
    max_tokens: int = 700,
    retries: int = 2,
) -> ExecResult:
    prov = normalize_provider(provider) if provider else infer_provider(model_id)
    fn = _DISPATCH.get(prov)
    if fn is None:
        return ExecResult(False, "", 0, 0, 0, None, model_id, prov, f"unknown provider '{provider}'")

    last_err = None
    for attempt in range(retries + 1):
        t0 = time.monotonic()
        try:
            text, in_tok, out_tok = fn(model_id, prompt, max_tokens)
            latency_ms = int((time.monotonic() - t0) * 1000)
            return ExecResult(
                ok=True,
                text=text,
                in_tokens=in_tok,
                out_tokens=out_tok,
                latency_ms=latency_ms,
                cost_usd=pricing.cost_usd(model_id, in_tok, out_tok),
                model_id=model_id,
                provider=prov,
            )
        except Exception as exc:  # noqa: BLE001 — surface as a failure result
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
    return ExecResult(False, "", 0, 0, 0, None, model_id, prov, last_err)
