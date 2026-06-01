"""Pipeline runner — drive M1 -> M10 in series.

For now (Phase B MVP) this module re-exports the proven `_research_agent.py`
flow as importable Python; the CLI wrapper at `backend.pipeline.cli` exposes
it as `pipeline run --thin / --from m1 --to m10 / ...`.

Phase B follow-up will replace the nbclient hops with direct calls into
`backend.m<N>.run.run_m<N>(...)` once those functions are fully lifted.
"""
from backend.pipeline.runner import run_pipeline

__all__ = ["run_pipeline"]
