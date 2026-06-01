"""Unified data ingestion for the V3 pipeline.

Three entry points produce the same `RunBundle` shape:

    from_run_id(run_id)             — load an existing RUN-* on disk
    from_synthetic(n_users, ...)    — generate via M2 then load
    from_fresh_csvs(input_dir)      — wrap a folder of {EDA,BVP,...}.csv files
                                       (no labels — used by deploy)

Once a bundle is constructed, every downstream module accepts it identically.
The bundle is a thin metadata wrapper — heavy data stays on disk under
`bundle.run_root` and is loaded lazily when modules need it.

Public API:
    RunBundle dataclass
    from_run_id(run_id, *, runs_root=None) -> RunBundle
    from_synthetic(n_users=15, duration_s=1800, seed=42, ...) -> RunBundle
    from_fresh_csvs(input_dir) -> RunBundle  (no participants/events; users only)
"""
from backend.ingest.bundle import RunBundle, UserRef
from backend.ingest.adapters import (
    from_run_id, from_synthetic, from_fresh_csvs,
)

__all__ = [
    "RunBundle", "UserRef",
    "from_run_id", "from_synthetic", "from_fresh_csvs",
]
