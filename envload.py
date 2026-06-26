"""Zero-dependency .env loader. Import this first; it populates os.environ from a
local `.env` file (without overwriting variables already set in the environment)."""

from __future__ import annotations

import os


def load_env(path: str = ".env") -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    full = path if os.path.isabs(path) else os.path.join(here, path)
    if not os.path.exists(full):
        return
    with open(full, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def require(*names: str) -> dict:
    """Return the named env vars, raising a clear error listing any that are missing."""
    load_env()
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(
            "Missing required environment variables: "
            + ", ".join(missing)
            + "\nSet them in a `.env` file (see .env.example)."
        )
    return {n: os.environ[n] for n in names}


# Load on import for convenience.
load_env()
