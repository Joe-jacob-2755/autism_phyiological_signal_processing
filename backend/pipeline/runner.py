"""Pipeline runner — chain M1 -> M10 via direct module calls.

For each step we call `run_module_in_process(module_name, **kwargs)` from
`backend.pipeline.direct`, which exec's the matching builder cells in a
shared namespace (no nbclient kernel boot).

M2 is the exception: it has no builder file yet, so we fall back to
nbclient via `backend.ingest.from_synthetic` for synthesis. Once M2 has a
builder, the whole chain is direct.

Outputs (REPORT-* shape) match `_research_agent.py` so consumers don't
care which runner produced them.
"""
from __future__ import annotations

import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.core.helpers import (
    atomic_write_df, atomic_write_json, packages_snapshot,
)
from backend.core.paths import RUNS_ROOT, resolve_latest_run, resolve_latest_subdir
from backend.ingest import from_run_id, from_synthetic, RunBundle
from backend.pipeline.direct import run_module_in_process


SOURCE_TAG = "pipeline_v2"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _step(label: str, fn) -> dict:
    """Time-wrap one step. Returns {label, elapsed_s, status, error}."""
    print(f"\n[step] {label}")
    t0 = time.perf_counter()
    try:
        fn()
        return {"label": label, "elapsed_s": time.perf_counter() - t0,
                "status": "ok", "error": None}
    except Exception as ex:
        import traceback
        return {"label": label, "elapsed_s": time.perf_counter() - t0,
                "status": "error",
                "error": f"{type(ex).__name__}: {ex}",
                "traceback": traceback.format_exc()[:1500]}


def run_pipeline(
    *,
    n_users: int = 15,
    duration_s: int = 1800,
    seed: int = 42,
    thin: bool = False,
) -> int:
    """Run the full M2 → M10 chain via direct module calls.

    Returns 0 on success, 1 on partial failure.

    `thin=True` collapses to 5 users × 240 s × reduced HPO budgets — useful
    for plumbing checks (~10 min wall-time on this CPU box).
    """
    if thin:
        n_users, duration_s = 5, 240

    started_at = _now_iso()
    t0 = time.perf_counter()

    print("=" * 72)
    print(f"Pipeline runner — {n_users}u × {duration_s}s, seed={seed}, thin={thin}")
    print("=" * 72)

    timings: list[dict] = []

    # ─── M2: synthesise (nbclient — no builder) ────────────────────────
    print(f"\n[step] M2 — synthesise {n_users} users × {duration_s} s")
    bundle: RunBundle | None = None
    t_step = time.perf_counter()
    try:
        bundle = from_synthetic(n_users=n_users, duration_s=duration_s, seed=seed,
                                 events_per_user=12 if not thin else 4)
    except Exception as ex:
        timings.append({"label": "M2", "elapsed_s": time.perf_counter() - t_step,
                        "status": "error", "error": f"{type(ex).__name__}: {ex}"})
        return _emit_partial(timings, started_at, t0, run_root=None,
                              reason="M2 failed")
    timings.append({"label": "M2", "elapsed_s": time.perf_counter() - t_step,
                    "status": "ok", "error": None})
    run_id = bundle.run_id
    run_root = bundle.run_root
    print(f"M2 ok: {run_id}")

    # ─── M3..M10 chain via direct calls ────────────────────────────────
    chain: list[tuple[str, dict]] = [
        ("M3 (annotation)", {"module": "m3",
                              "kwargs": {"run_id": run_id, "mode": "load_by_run_id"}}),
        ("M4 (split)",      {"module": "m4",
                              "kwargs": {"run_id": run_id, "seed": seed,
                                          "strategy": "random"}}),
        ("M5 (EDA)",        {"module": "m5",
                              "kwargs": {"run_id": run_id, "seed": seed,
                                          "enable_tsne": not thin}}),
        ("M6 (preprocess)", {"module": "m6",
                              "kwargs": {"run_id": run_id, "seed": seed}}),
        ("M7 (features)",   {"module": "m7",
                              "kwargs": {"run_id": run_id, "seed": seed,
                                          "windows": [15] if thin else [15, 30]}}),
        ("M8a (classifiers)", {"module": "m8a",
                                "kwargs": {"run_id": run_id, "seed": seed,
                                            "n_iter_hpo": 2 if thin else 10,
                                            "cv_folds": 2 if thin else 3,
                                            "families": (
                                                ["RandomForest", "LogReg"] if thin
                                                else ["RandomForest", "LogReg",
                                                      "SVM", "DecisionTree",
                                                      "XGBoost", "KMeans",
                                                      "GMM", "IsolationForest"])}}),
        ("M8b (sequence)",  {"module": "m8b",
                              "kwargs": {"run_id": run_id, "seed": seed,
                                          "epochs": 2 if thin else 10,
                                          "archs": ["BiLSTM"] if thin
                                                    else ["BiLSTM", "GRU"]}}),
    ]

    # M8a / M8b produce IDs we need for M9 / M9b / M10.
    m8a_id = m8b_id = m9_id = m9b_id = None

    for label, spec in chain:
        t_step = time.perf_counter()
        try:
            ns = run_module_in_process(
                spec["module"],
                **{**{"mode": "run"}, **spec["kwargs"]},
            )
            timings.append({"label": label,
                            "elapsed_s": time.perf_counter() - t_step,
                            "status": "ok", "error": None})
            print(f"{label} ok in {time.perf_counter() - t_step:.1f}s")
        except Exception as ex:
            timings.append({"label": label,
                            "elapsed_s": time.perf_counter() - t_step,
                            "status": "error",
                            "error": f"{type(ex).__name__}: {ex}"})
            print(f"{label} FAILED: {ex}", file=sys.stderr)
            return _emit_partial(timings, started_at, t0, run_root=run_root,
                                  reason=f"{label} failed")

    # M8a / M8b artefact IDs (for M9 onwards).
    bundle = from_run_id(run_id)  # refresh — picks up new artefacts
    m8a_dir = bundle.latest_models_subdir("M8A")
    m8b_dir = bundle.latest_models_subdir("M8B")
    m8a_id = m8a_dir.name if m8a_dir else None
    m8b_id = m8b_dir.name if m8b_dir else None
    if not m8a_id:
        return _emit_partial(timings, started_at, t0, run_root=run_root,
                              reason="no M8A-* after M8a step")

    # ─── M9 / M9b / M10 ────────────────────────────────────────────────
    for label, spec in [
        ("M9 (eval)",       {"module": "m9",
                              "kwargs": {"run_id": run_id, "m8a_id": m8a_id,
                                          "m8b_id": m8b_id, "seed": seed,
                                          "pipeline_replay": True,
                                          "demographics_audit": True}}),
    ]:
        t_step = time.perf_counter()
        try:
            ns = run_module_in_process(
                spec["module"],
                **{**{"mode": "run"}, **spec["kwargs"]},
            )
            timings.append({"label": label,
                            "elapsed_s": time.perf_counter() - t_step,
                            "status": "ok", "error": None})
            print(f"{label} ok in {time.perf_counter() - t_step:.1f}s")
        except Exception as ex:
            timings.append({"label": label,
                            "elapsed_s": time.perf_counter() - t_step,
                            "status": "error",
                            "error": f"{type(ex).__name__}: {ex}"})
            print(f"{label} FAILED: {ex}", file=sys.stderr)
            return _emit_partial(timings, started_at, t0, run_root=run_root,
                                  reason=f"{label} failed")

    # Pull M9 ID, then run M9b.
    bundle = from_run_id(run_id)
    m9_dir = bundle.latest_subdir("eval")
    m9_id = m9_dir.name if m9_dir else None
    if not m9_id:
        return _emit_partial(timings, started_at, t0, run_root=run_root,
                              reason="no M9-* after M9 step")

    for label, spec in [
        ("M9b (confidence)", {"module": "m9b",
                                "kwargs": {"run_id": run_id, "m9_id": m9_id,
                                            "top_k": 3, "fit_calibrator": True,
                                            "demographics_audit": True,
                                            "pipeline_replay": True}}),
    ]:
        t_step = time.perf_counter()
        try:
            ns = run_module_in_process(
                spec["module"],
                **{**{"mode": "run"}, **spec["kwargs"]},
            )
            timings.append({"label": label,
                            "elapsed_s": time.perf_counter() - t_step,
                            "status": "ok", "error": None})
            print(f"{label} ok in {time.perf_counter() - t_step:.1f}s")
        except Exception as ex:
            timings.append({"label": label,
                            "elapsed_s": time.perf_counter() - t_step,
                            "status": "error",
                            "error": f"{type(ex).__name__}: {ex}"})
            print(f"{label} FAILED: {ex}", file=sys.stderr)
            return _emit_partial(timings, started_at, t0, run_root=run_root,
                                  reason=f"{label} failed")

    bundle = from_run_id(run_id)
    m9b_dir = bundle.latest_subdir("confidence")
    m9b_id = m9b_dir.name if m9b_dir else None

    if m9b_id:
        for label, spec in [
            ("M10 (XAI)",   {"module": "m10",
                              "kwargs": {"run_id": run_id, "m9b_id": m9b_id,
                                          "top_k": 1,
                                          "n_background": 20 if thin else 100,
                                          "ig_n_steps": 16 if thin else 50,
                                          "demographics_audit": True}}),
        ]:
            t_step = time.perf_counter()
            try:
                ns = run_module_in_process(
                spec["module"],
                **{**{"mode": "run"}, **spec["kwargs"]},
            )
                timings.append({"label": label,
                                "elapsed_s": time.perf_counter() - t_step,
                                "status": "ok", "error": None})
                print(f"{label} ok in {time.perf_counter() - t_step:.1f}s")
            except Exception as ex:
                timings.append({"label": label,
                                "elapsed_s": time.perf_counter() - t_step,
                                "status": "error",
                                "error": f"{type(ex).__name__}: {ex}"})
                print(f"{label} FAILED: {ex}", file=sys.stderr)
                return _emit_partial(timings, started_at, t0, run_root=run_root,
                                      reason=f"{label} failed")

    # ─── Finalise: write a research/REPORT-* manifest ────────────────────
    total_elapsed = time.perf_counter() - t0
    finished_at = _now_iso()
    research_root = run_root / "research"
    research_root.mkdir(parents=True, exist_ok=True)
    from backend.core.paths import auto_id
    report_id = auto_id(research_root, "REPORT")
    report_dir = research_root / report_id
    report_dir.mkdir(parents=True, exist_ok=True)

    atomic_write_df(report_dir / "timings_per_step.csv", pd.DataFrame(timings))
    atomic_write_json(report_dir / "manifest.json", {
        "source_tag": SOURCE_TAG,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_elapsed_s": total_elapsed,
        "run_id": run_id,
        "n_users": n_users,
        "duration_s": duration_s,
        "seed": seed,
        "thin": thin,
        "host": socket.gethostname(),
        "packages": packages_snapshot(),
        "upstream_ids": {
            "m8a_id": m8a_id, "m8b_id": m8b_id,
            "m9_id": m9_id, "m9b_id": m9b_id,
        },
        "n_steps_completed": sum(1 for t in timings if t["status"] == "ok"),
    })
    print(f"\nOK — pipeline report at {report_dir}/manifest.json")
    print(f"   run: {run_id}")
    print(f"   total elapsed: {total_elapsed/60:.1f} min")
    return 0


def _emit_partial(timings: list[dict], started_at: str, t0: float,
                   run_root: Path | None, reason: str) -> int:
    total_elapsed = time.perf_counter() - t0
    if run_root is None:
        run_root = RUNS_ROOT / "_pipeline_partial"
        run_root.mkdir(parents=True, exist_ok=True)
    research_root = run_root / "research"
    research_root.mkdir(parents=True, exist_ok=True)
    from backend.core.paths import auto_id
    report_id = auto_id(research_root, "REPORT")
    report_dir = research_root / f"{report_id}-PARTIAL"
    report_dir.mkdir(parents=True, exist_ok=True)
    if timings:
        atomic_write_df(report_dir / "timings_per_step.csv", pd.DataFrame(timings))
    atomic_write_json(report_dir / "manifest.json", {
        "source_tag": SOURCE_TAG, "status": "partial", "reason": reason,
        "started_at": started_at, "total_elapsed_s": total_elapsed,
    })
    print(f"\nPARTIAL REPORT: {report_dir}")
    print(f"reason: {reason}")
    print(f"elapsed: {total_elapsed/60:.1f} min")
    return 1
