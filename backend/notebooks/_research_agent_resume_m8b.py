"""Resume the research agent at M8b with a drastically reduced scope.

The full-scope M8b override (BiLSTM + GRU x 2 windows x 16 HPO points x
10 epochs = ~64 training runs) hit the 8-hour per-cell timeout on CPU
during the 15u/1800s run. M1-M8a all completed successfully. This script
preserves that work and continues from M8b -> M9 -> M9b -> M10 with a
single-arch / single-window / single-hparam / 5-epoch budget.

Usage:
    py -3 -X utf8 backend/notebooks/_research_agent_resume_m8b.py

Inputs are auto-resolved from disk:
    RUN_ID  = latest RUN-* under backend/data/runs/
    M8A_ID  = latest M8A-* under <run>/models/

Override values can be tuned at the top of this file.
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# Reuse all infrastructure from the main agent.
import _research_agent as RA


# ─────────────────────────── reduced M8b override ─────────────────────


def _override_m8b_reduced(run_id: str) -> str:
    """Single-arch, single-window, single-hparam, 5-epoch budget.

    Drops GRU (BiLSTM only), drops 30s window (15s only), grid is one
    point per dim (1x1x1x1=1 trial), epochs=5 (was 10), patience=2
    (was 3). Quantization stays on so M9 has ONNX to evaluate.
    """
    return f'''# === resume override -- _research_agent_resume_m8b.py (M8b) ===
M8B_MODE = "run"
M8B_RUN_ID = "{run_id}"
M8B_WINDOWS = [15]
M8B_ARCHS = ["BiLSTM"]
M8B_HPARAM_GRID = {{"hidden": [64], "n_layers": [1], "dropout": [0.2], "lr": [1e-3]}}
M8B_EPOCHS = 5
M8B_BATCH = 32
M8B_PATIENCE = 2
M8B_QUANTIZE = True
M8B_SEED = {RA.SEED}
print(f"M8b RESUME OVERRIDE: {{M8B_RUN_ID}} archs={{M8B_ARCHS}} windows={{M8B_WINDOWS}}")
'''


# ─────────────────────────── auto-resolve upstream IDs ─────────────────


def _resolve_latest_run() -> str:
    runs = sorted(
        p.name for p in RA.RUNS_ROOT.iterdir()
        if p.is_dir() and p.name.startswith("RUN-")
    )
    if not runs:
        raise SystemExit("No RUN-* found under backend/data/runs/")
    return runs[-1]


def _resolve_m8a(run_root: Path) -> str:
    m8a = RA._resolve_latest_subdir(run_root, "models", "M8A")
    if m8a is None:
        raise SystemExit(f"No M8A-* found under {run_root}/models/")
    return m8a


# ─────────────────────────── main ──────────────────────────────────────


def main() -> int:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    run_id = os.environ.get("RESUME_RUN_ID") or _resolve_latest_run()
    run_root = RA.RUNS_ROOT / run_id
    m8a_id = os.environ.get("RESUME_M8A_ID") or _resolve_m8a(run_root)

    print("=" * 72)
    print("Research agent — RESUME M8b -> M10 (reduced scope)")
    print(f"  run_id = {run_id}")
    print(f"  m8a_id = {m8a_id}")
    print("  M8b: BiLSTM only, 15s window, 1 hparam point, 5 epochs")
    print("=" * 72)

    timings_per_nb: list[dict] = []
    timings_per_cell: list[dict] = []
    notebook_outputs_dir = Path(tempfile.mkdtemp(prefix="research_resume_outputs_"))

    def _save_outputs(name: str, r: dict) -> None:
        RA._atomic_write_text(
            notebook_outputs_dir / f"{name}.txt",
            (r.get("stdout") or "") + "\n---STDERR---\n"
            + (r.get("stderr") or "")
        )

    def _step(label: str, order: int, nb: str, override: str, timeout: int) -> dict:
        print(f"\n[{label}] {nb}")
        res = RA._run_notebook(
            RA.NB_DIR / nb, override, label=label, timeout=timeout,
        )
        timings_per_nb.append({
            "order": order, "nb": nb,
            "n_cells": res["n_cells"],
            "duration_s": res["total_s"],
            "status": res["status"],
        })
        timings_per_cell.extend(res["cells"])
        _save_outputs(nb.replace(".ipynb", ""), res)
        return res

    # --- M8b reduced ---
    res = _step("9/12 M8b", 9, "08_M8b_sequence.ipynb",
                _override_m8b_reduced(run_id), timeout=7200)
    if res["status"] != "ok":
        print(f"M8b FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial(run_root, timings_per_nb, timings_per_cell,
                             started, started_at, run_id, m8a_id,
                             reason="M8b failed",
                             notebook_outputs_dir=notebook_outputs_dir)
    m8b_id = RA._resolve_latest_subdir(run_root, "models", "M8B")
    if m8b_id is None:
        return _emit_partial(run_root, timings_per_nb, timings_per_cell,
                             started, started_at, run_id, m8a_id,
                             reason="no M8B-* dir after M8b",
                             notebook_outputs_dir=notebook_outputs_dir)
    print(f"M8b ok in {res['total_s']:.1f}s ({m8b_id})")

    # --- M9 evaluation ---
    res = _step("10/12 M9", 10, "09_M9_evaluation.ipynb",
                RA._override_m9(run_id, m8a_id, m8b_id, thin=False),
                timeout=3600)
    if res["status"] != "ok":
        print(f"M9 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial(run_root, timings_per_nb, timings_per_cell,
                             started, started_at, run_id, m8a_id,
                             reason="M9 failed", m8b_id=m8b_id,
                             notebook_outputs_dir=notebook_outputs_dir)
    m9_id = RA._resolve_latest_subdir(run_root, "eval", "M9")
    print(f"M9 ok in {res['total_s']:.1f}s ({m9_id})")

    # --- M9b confidence ---
    res = _step("11/12 M9b", 11, "09b_M9b_confidence.ipynb",
                RA._override_m9b(run_id, m9_id, thin=False),
                timeout=3600)
    if res["status"] != "ok":
        print(f"M9b FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial(run_root, timings_per_nb, timings_per_cell,
                             started, started_at, run_id, m8a_id,
                             reason="M9b failed", m8b_id=m8b_id, m9_id=m9_id,
                             notebook_outputs_dir=notebook_outputs_dir)
    m9b_id = RA._resolve_latest_subdir(run_root, "confidence", "M9B")
    print(f"M9b ok in {res['total_s']:.1f}s ({m9b_id})")

    # --- M10 XAI ---
    res = _step("12/12 M10", 12, "10_M10_xai.ipynb",
                RA._override_m10(run_id, m9b_id, thin=False),
                timeout=5400)
    if res["status"] != "ok":
        print(f"M10 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial(run_root, timings_per_nb, timings_per_cell,
                             started, started_at, run_id, m8a_id,
                             reason="M10 failed", m8b_id=m8b_id, m9_id=m9_id,
                             m9b_id=m9b_id,
                             notebook_outputs_dir=notebook_outputs_dir)
    print(f"M10 ok in {res['total_s']:.1f}s")

    # --- finalise: write REPORT-* under <run>/research/ ---
    total_elapsed = time.perf_counter() - started
    finished_at = datetime.now(timezone.utc).isoformat()

    research_root = run_root / "research"
    report_id = RA._auto_report_id(research_root)
    report_dir = research_root / report_id
    report_dir.mkdir(parents=True, exist_ok=True)

    final_outputs = report_dir / "notebook_outputs"
    final_outputs.mkdir(exist_ok=True)
    if notebook_outputs_dir.exists():
        for f in notebook_outputs_dir.iterdir():
            shutil.move(str(f), str(final_outputs / f.name))
        notebook_outputs_dir.rmdir()

    links = RA._collect_artefact_links(run_root)
    RA._atomic_write_json(report_dir / "links.json",
                          {k: RA._dual(v, v) for k, v in links.items()})

    df_cells = pd.DataFrame(timings_per_cell)
    RA._atomic_write_df(report_dir / "timings.csv", df_cells)

    df_nb = pd.DataFrame(timings_per_nb)
    RA._atomic_write_df(report_dir / "timings_per_notebook.csv", df_nb)

    manifest = {
        "source_tag": "research_v1_resume_m8b",
        "run_id": run_id,
        "n_users": 15,
        "duration_s": 1800,
        "seed": RA.SEED,
        "windows": [15],
        "thin": False,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_elapsed_s": total_elapsed,
        "host": socket.gethostname(),
        "py_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": RA._packages_snapshot(),
        "upstream_ids": {
            "m8a_id": m8a_id,
            "m8b_id": m8b_id,
            "m9_id": m9_id,
            "m9b_id": m9b_id,
        },
        "resume_note": (
            "Resumed from M8b after CPU CellTimeoutError on full-scope "
            "BiLSTM+GRU x 2-window x 16-HPO. Reduced to BiLSTM-only, "
            "15s window, 1 HPO point, 5 epochs."
        ),
    }
    RA._atomic_write_json(report_dir / "manifest.json", manifest)

    RA._render_summary_html(
        run_root=run_root,
        manifest=manifest,
        timings_per_nb=timings_per_nb,
        timings_per_cell=timings_per_cell,
        links=links,
        out_path=report_dir / "summary.html",
    )

    print("\n" + "=" * 72)
    print(f"OK — resume report at {report_dir / 'summary.html'}")
    print(f"   run: {run_id}")
    print(f"   total elapsed (resume): {total_elapsed/60:.1f} min")
    print("=" * 72)
    return 0


def _emit_partial(run_root, timings_per_nb, timings_per_cell, started,
                  started_at, run_id, m8a_id, *, reason: str,
                  m8b_id=None, m9_id=None, m9b_id=None,
                  notebook_outputs_dir=None) -> int:
    total_elapsed = time.perf_counter() - started
    research_root = run_root / "research"
    report_id = RA._auto_report_id(research_root)
    report_dir = research_root / f"{report_id}-PARTIAL"
    report_dir.mkdir(parents=True, exist_ok=True)

    if notebook_outputs_dir and notebook_outputs_dir.exists():
        final_outputs = report_dir / "notebook_outputs"
        final_outputs.mkdir(exist_ok=True)
        for f in notebook_outputs_dir.iterdir():
            shutil.move(str(f), str(final_outputs / f.name))
        notebook_outputs_dir.rmdir()

    if timings_per_cell:
        RA._atomic_write_df(report_dir / "timings.csv",
                            pd.DataFrame(timings_per_cell))
    if timings_per_nb:
        RA._atomic_write_df(report_dir / "timings_per_notebook.csv",
                            pd.DataFrame(timings_per_nb))
    RA._atomic_write_json(report_dir / "manifest.json", {
        "source_tag": "research_v1_resume_m8b",
        "status": "partial",
        "reason": reason,
        "run_id": run_id,
        "started_at": started_at,
        "total_elapsed_s": total_elapsed,
        "upstream_ids": {
            "m8a_id": m8a_id, "m8b_id": m8b_id,
            "m9_id": m9_id, "m9b_id": m9b_id,
        },
    })
    print(f"\nPARTIAL REPORT: {report_dir}")
    print(f"reason: {reason}")
    print(f"elapsed: {total_elapsed/60:.1f} min")
    return 1


if __name__ == "__main__":
    sys.exit(main())
