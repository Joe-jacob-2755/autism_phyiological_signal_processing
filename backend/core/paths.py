"""Path resolution helpers shared across modules.

`RUNS_ROOT` is the canonical location for all run artefacts. Every helper
here resolves either an absolute path or a sentinel `None` — they never
raise on missing inputs (the caller decides whether absence is fatal).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path


# Canonical runs root: backend/data/runs/.
# Resolved via parents because `backend/core/paths.py` -> `backend/`.
BACKEND_DIR = Path(__file__).resolve().parent.parent
RUNS_ROOT = (BACKEND_DIR / "data" / "runs").resolve()


def resolve_latest_run(runs_root: Path | None = None) -> Path | None:
    """Return the most-recent RUN-* directory under `runs_root`, or None."""
    root = runs_root or RUNS_ROOT
    if not root.exists():
        return None
    cands = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("RUN-")]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def resolve_latest_subdir(parent: Path, prefix: str) -> str | None:
    """Return the name of the most-recent `<prefix>-*` directory under `parent`."""
    if not parent.exists():
        return None
    cands = [p for p in parent.iterdir()
             if p.is_dir() and p.name.startswith(f"{prefix}-")]
    if not cands:
        return None
    return max(cands, key=lambda p: p.stat().st_mtime).name


def auto_id(parent: Path, prefix: str) -> str:
    """Return a fresh `<prefix>-YYYYMMDD-HHMMSS-NNNN` ID under `parent`.

    Increments NNNN until a free name is found (so two researchers running
    the same module in the same second still get distinct folders).
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = (
        [p.name for p in parent.glob(f"{prefix}-{stamp}-*")] if parent.exists() else []
    )
    return f"{prefix}-{stamp}-{len(existing) + 1:04d}"
