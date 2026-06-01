"""RunBundle + UserRef — the unified data shape passed between modules.

A `RunBundle` is a lazy reference to a RUN-* folder on disk. Heavy data
(per-signal CSVs, features, models) stays on disk; the bundle holds only
metadata + path resolution helpers.

Why a bundle (vs. just a `Path`)? Because three different sources produce
the same shape:
  - synthetic generation (M2)
  - existing run on disk
  - fresh wearable export (deploy)

A unified bundle lets every downstream module accept a single argument
without caring where the data originated. It also normalises paths,
canonicalises which annotation overlay to use (M3 if present, else raw),
and exposes a uniform `users()` iterator.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd


@dataclass
class UserRef:
    """Lightweight reference to one user's data inside a run."""
    user_id: str
    user_root: Path
    raw_csv_dir: Path             # where {EDA,BVP,...}.csv live
    annotated_dir: Path | None = None      # M3 overlay (preferred when present)
    preprocessed_dir: Path | None = None   # M6 overlay
    features_dir: Path | None = None       # M7 overlay (latest FE-*)
    has_labels: bool = True

    def combined_csv(self) -> Path:
        """Return the canonical 64 Hz combined CSV (annotated > raw)."""
        if self.annotated_dir is not None and (self.annotated_dir / "combined.csv").exists():
            return self.annotated_dir / "combined.csv"
        return self.raw_csv_dir / "combined.csv"

    def signal_csv(self, signal: str) -> Path:
        """Return path to one of {EDA, BVP, IBI, ST, ACC, RR}.csv."""
        return self.raw_csv_dir / f"{signal}.csv"


@dataclass
class RunBundle:
    """Metadata wrapper around one RUN-*.

    `run_root` is the canonical RUN-* directory on disk. `users` is an
    ordered list of `UserRef`. `participants_df` and `events_df` are loaded
    lazily on first access.
    """
    run_id: str
    run_root: Path
    source: str                         # "synthetic" | "run_id" | "fresh_csvs"
    users: list[UserRef] = field(default_factory=list)
    has_labels: bool = True

    # Cached loaders ------------------------------------------------------
    _participants_cache: pd.DataFrame | None = field(default=None, repr=False)
    _events_cache: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def participants_df(self) -> pd.DataFrame:
        """Lazy-load participants.csv. Returns empty DataFrame if absent."""
        if self._participants_cache is None:
            p = self.run_root / "participants.csv"
            self._participants_cache = pd.read_csv(p) if p.exists() else pd.DataFrame()
        return self._participants_cache

    @property
    def events_df(self) -> pd.DataFrame:
        """Lazy-load events.csv (M3 overlay preferred). Empty if absent."""
        if self._events_cache is None:
            m3_p = self.run_root / "events_m3.csv"
            base_p = self.run_root / "events.csv"
            p = m3_p if m3_p.exists() else base_p
            self._events_cache = pd.read_csv(p) if p.exists() else pd.DataFrame()
        return self._events_cache

    def iter_users(self) -> Iterator[UserRef]:
        """Iterate users in the bundle."""
        yield from self.users

    @property
    def n_users(self) -> int:
        return len(self.users)

    def latest_subdir(self, kind: str) -> Path | None:
        """Resolve `<run>/<kind>/<KIND>-*` for kind in
        {splits, eda, models, eval, confidence, xai, research}.

        For prefixed-named kinds: 'splits' has SPLIT-*; 'models' has both
        M8A-* and M8B-* (use latest_models_subdir for those).
        """
        prefix_map = {
            "splits":     "SPLIT",
            "eda":        "EDA",
            "eval":       "M9",
            "confidence": "M9B",
            "xai":        "M10",
            "research":   "REPORT",
        }
        prefix = prefix_map.get(kind, kind.upper())
        parent = self.run_root / kind
        if not parent.exists():
            return None
        cands = [p for p in parent.iterdir() if p.is_dir() and p.name.startswith(f"{prefix}-")]
        if not cands:
            return None
        return max(cands, key=lambda p: p.stat().st_mtime)

    def latest_models_subdir(self, prefix: str) -> Path | None:
        """Resolve the latest <run>/models/<prefix>-* for prefix in {M8A, M8B}."""
        parent = self.run_root / "models"
        if not parent.exists():
            return None
        cands = [p for p in parent.iterdir() if p.is_dir() and p.name.startswith(f"{prefix}-")]
        if not cands:
            return None
        return max(cands, key=lambda p: p.stat().st_mtime)

    def __repr__(self) -> str:
        return (f"RunBundle(run_id={self.run_id!r}, source={self.source!r}, "
                f"n_users={self.n_users}, has_labels={self.has_labels})")
