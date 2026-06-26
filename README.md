# Minima Demo — A Model Router That Learns to Review PRs

Showcases [Minima](https://docs.minima.sh): a *recommend-only* model router that
**continuously improves and calibrates**. A pull request is a bundle of review work of very
different difficulty — summarizing a change is trivial, auditing an auth-token path is hard.
We decompose each PR into review sub-tasks and let Minima pick the model for each. Minima
**learns** from feedback to push easy work onto cheap/fast models while keeping the hard,
security-sensitive review on a capable one — cutting cost and latency while holding success.

Two modes:

- **LIVE (default)** — real Minima recommendations driving **real model calls** (Claude /
  Gemini / OpenAI), measured against a fixed top-model baseline.
- **offline** — a deterministic simulation, no keys, for explaining the idea on a stage.

---

## LIVE

```bash
python -m venv .venv && .venv/bin/pip install minima-cli anthropic google-genai openai
cp .env.example .env          # then fill in your keys (gitignored)
.venv/bin/python probe.py     # cheap: confirm keys + catalog + one recommend/feedback
.venv/bin/python run.py --iterations 20 --max-spend 40
```

`.env` keys: `MUBIT_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENAI_API_KEY`,
and optional `MINIMA_BASE_URL` (default `https://api.minima.sh`).

**What it does each run:**
1. Fresh Minima `namespace` (`pr-demo-<uuid>`) → starts cold, learns from scratch.
2. **Baseline pass** — every review task once on the most capable catalog model.
3. **N iterations** of the real loop: `POST /v1/recommend` → run the recommended model on
   its provider → score it (LLM judge + a programmatic bug-catch check) → `POST /v1/feedback`
   with real cost / tokens / latency. A hard **spend cap** stops the run early if hit.
4. Writes `out/report.html` (charts + side-by-side review diff) and a terminal summary.

**Headline:** routed runs are dramatically cheaper and faster than the all-premium baseline,
and after a cold-start iteration or two Minima learns to route the security review to a
capable model so it **catches the planted auth bug** — success ≈ baseline at a fraction of cost.

```bash
python run.py --iterations 20 --max-spend 40   # default
python run.py --tradeoff 8                       # quality-first
python run.py --baseline-model claude-opus-4-8   # override baseline
python run.py --diff auth_token_refresh.diff     # subset of PRs
```

### How scoring works (honest by design)
The judge model is fixed across the run. For the auth review, a **programmatic check**
decides whether the inverted token-expiry bug was actually identified — independent of the
judge. The score fed back to Minima is the judge quality, capped low when a bug task misses
the bug, so Minima genuinely *learns* which models are good on hard clusters. Nothing is
hard-coded to protect the bug.

### Live files
| File | Role |
|---|---|
| `minima_live.py` | REST client for the hosted Minima API (`/v1/recommend`, `/v1/feedback`, …) |
| `providers.py` | execute a model on Anthropic / Gemini / OpenAI; returns text + tokens + latency + cost |
| `pricing.py` | `$/1M`-token table (prefers the live catalog) → `actual_cost_usd` |
| `judge.py` | fixed LLM judge (0–1) + programmatic bug-catch check → outcome |
| `live_pipeline.py` | orchestration: fresh namespace, baseline-once, spend-capped learning loop |
| `report.py` | self-contained HTML dashboard + terminal summary + `run.json` |
| `probe.py` | cheap discovery (health / catalog / one recommend+feedback) |

> The documented `minima_client` pip package isn't published yet; `minima-cli` ships the
> server + schemas and `mubit` is the memory SDK, so `minima_live.py` calls the REST API
> directly. Swapping to an official client later only touches `minima_live.py`.

---

## Offline (no keys, deterministic)

```bash
python run.py --offline                  # learning progression, terminal dashboard
python run.py --offline --tradeoff 1     # cost-first   |   --tradeoff 9 quality-first
```

A `SimulatedMinima` (`minima.py`) reproduces the cold → warming → mature progression against
a hidden ground-truth quality table in `models.py` (`simulation.py` + `dashboard.py` render
it). Deterministic and network-free — safe to run on a stage. ~63% steady-state savings, bug
caught every cycle.

| File | Role |
|---|---|
| `decompose.py` | unified diff → review sub-tasks with diff-derived signals (shared) |
| `minima.py` | `SimulatedMinima` learning core (offline) |
| `simulation.py` / `dashboard.py` | offline progression driver + terminal dashboard |
| `diffs/` | curated PRs, including `auth_token_refresh.diff` with the planted bug |
