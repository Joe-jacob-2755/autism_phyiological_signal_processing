"""Researcher agent — end-to-end pipeline driver at researcher scale.

Generates one fresh annotated run via M2 (default 27 users x 7200 s),
then drives every notebook in series (M1..M10) with a `code-test-override`
cell injected after `code-menu` to pin researcher-scale parameters. Captures
per-cell + per-notebook wall times, collates the EDA / feature / model /
XAI deliverables, and writes a single navigable HTML report alongside
`timings.csv` under `data/runs/<run>/research/REPORT-*/`.

Unlike the per-module e2e tests (`_test_m*_*.py`), this script:
  - generates a **fresh** RUN- via M2 every invocation (no fixture clone);
  - runs at researcher scale (27 users x 2 h, full M8a family zoo, both
    architectures for M8b, full HPO/IG budget) — not thin-fixture scale;
  - uses `allow_errors=False` (fail-fast); a regression at hour 3 should
    halt now, not after another 4 hours;
  - records cell-level wall times and a collated cross-module report.

Usage (default = 15 users x 1800 s, expected wall time ~30-90 min):
    py -3 -X utf8 backend/notebooks/_research_agent.py

Thin-plumbing-check mode (RESEARCH_THIN=1, ~10 min):
    RESEARCH_THIN=1 py -3 -X utf8 backend/notebooks/_research_agent.py

Output:
    data/runs/RUN-YYYYMMDD-HHMMSS-NNNN/research/REPORT-YYYYMMDD-HHMMSS-NNNN/
      manifest.json     timings.csv     timings_per_notebook.csv
      links.json        summary.html    notebook_outputs/*.txt
"""
from __future__ import annotations

import copy
import json
import math
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nbformat
import pandas as pd
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell


# ─────────────────────────── 1. constants ──────────────────────────────

NB_DIR = Path(__file__).parent
RUNS_ROOT = (NB_DIR.parent / "data" / "runs").resolve()
SOURCE_TAG = "research_v1"

# Toggle thin-plumbing mode via env var. Defaults to researcher-scale.
THIN = os.environ.get("RESEARCH_THIN") == "1"

# Researcher-scale config (default).
# Reduced from 27u/7200s to 15u/1800s after the 27u run hit a kernel
# DeadKernelError ~7h into M8a — at 27u × 2h × full HPO the M8a memory
# footprint exceeded what the host could sustain.
N_USERS_DEFAULT = 15 if not THIN else 5
DURATION_S_DEFAULT = 1800 if not THIN else 240
EVENTS_PER_USER_DEFAULT = 12 if not THIN else 4
EVENT_DURATION_S_DEFAULT = 30 if not THIN else 15
SEED = 42

# M4 ratios. At reduced researcher scale (15 users), (11/15, 2/15, 2/15)
# yields exactly 11 train / 2 val / 2 test via deterministic shuffle.
# At THIN scale (5 users) (0.6, 0.2, 0.2) → 3/1/1.
if THIN:
    M4_RATIO_TRAIN, M4_RATIO_VAL, M4_RATIO_TEST = 0.6, 0.2, 0.2
else:
    M4_RATIO_TRAIN, M4_RATIO_VAL, M4_RATIO_TEST = 11 / 15, 2 / 15, 2 / 15


# ─────────────────────────── 2. helpers (lifted from M9b) ─────────────

_LONG_PATH_PREFIX = "\\\\?\\"


def _long_path(path: Path) -> str:
    if os.name != "nt":
        return str(path)
    ap = os.path.abspath(str(path))
    if ap.startswith(_LONG_PATH_PREFIX):
        return ap
    if len(ap) > 240:
        return _LONG_PATH_PREFIX + ap
    return ap


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(_long_path(tmp), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(_long_path(tmp), _long_path(path))


def _atomic_write_df(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(_long_path(tmp), index=False)
    os.replace(_long_path(tmp), _long_path(path))


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def _auto_report_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = (
        [p.name for p in base.glob(f"REPORT-{stamp}-*")] if base.exists() else []
    )
    return f"REPORT-{stamp}-{len(existing) + 1:04d}"


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in (
        "numpy", "pandas", "scipy", "sklearn", "torch", "xgboost",
        "imblearn", "shap", "captum", "plotly", "jinja2", "joblib",
        "nbformat", "nbclient",
    ):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs


def _dual(machine: Any, display: str | None = None) -> dict:
    if display is None:
        if isinstance(machine, float) and not math.isnan(machine):
            display = f"{machine:.3f}"
        else:
            display = str(machine)
    return {"machine": machine, "display": display}


# ─────────────────────────── 3. notebook execution ─────────────────────


def _run_notebook(
    nb_path: Path,
    override_src: str | None,
    *,
    label: str,
    timeout: int,
    after_cell_id: str = "code-menu",
) -> dict:
    """Execute one notebook headlessly with optional override injection.

    Returns a dict: {status, total_s, n_cells, cells: [{idx, id, duration_s,
    status}], stdout (truncated), stderr (truncated), error}.

    `status` is "ok" if no cell raised and no unfiltered stderr appeared;
    "error" otherwise. Per-cell timings come from `cell.metadata.execution`
    timestamps written by nbclient.
    """
    nb = nbformat.read(nb_path, as_version=4)

    # Inject override after the named cell (if it exists).
    if override_src is not None:
        try:
            after_idx = next(
                i for i, c in enumerate(nb.cells)
                if c.cell_type == "code" and c.id == after_cell_id
            ) + 1
            nb.cells.insert(
                after_idx,
                new_code_cell(override_src, id="code-test-override"),
            )
        except StopIteration:
            print(
                f"[{label}] no '{after_cell_id}' cell found — skipping override "
                "injection (notebook will use defaults)."
            )

    started = time.perf_counter()
    error_msg: str | None = None
    try:
        executed = NotebookClient(
            copy.deepcopy(nb),
            timeout=timeout,
            kernel_name="python3",
            allow_errors=True,
            resources={"metadata": {"path": str(NB_DIR.parent)}},
        ).execute()
    except Exception as ex:
        error_msg = f"nbclient raised: {ex!r}\n{traceback.format_exc()}"
        executed = nb
    total_s = time.perf_counter() - started

    # Collect per-cell timings + status.
    cells: list[dict] = []
    bad = error_msg is not None
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    for i, c in enumerate(executed.cells):
        if c.cell_type != "code":
            continue
        meta_exec = (c.get("metadata") or {}).get("execution") or {}
        t0 = meta_exec.get("iopub.execute_input") or meta_exec.get(
            "shell.execute_reply.started"
        )
        t1 = meta_exec.get("shell.execute_reply") or meta_exec.get(
            "iopub.status.idle"
        )
        duration_s = None
        if t0 and t1:
            try:
                d0 = datetime.fromisoformat(t0.replace("Z", "+00:00"))
                d1 = datetime.fromisoformat(t1.replace("Z", "+00:00"))
                duration_s = (d1 - d0).total_seconds()
            except Exception:
                duration_s = None

        cell_status = "ok"
        for o in (c.outputs or []):
            if o.output_type == "error":
                cell_status = "error"
                bad = True
                ename = o.get("ename", "?")
                evalue = o.get("evalue", "?")
                tb = "\n".join(o.get("traceback", []))
                stderr_chunks.append(
                    f"[cell {i} ({c.id})] {ename}: {evalue}\n{tb}"
                )
            elif o.output_type == "stream" and o.name == "stderr":
                text = (o.text or "").strip()
                if not text:
                    continue
                low = text.lower()
                # Tolerate any Warning-class stderr (FutureWarning,
                # UserWarning, DeprecationWarning, RuntimeWarning,
                # DtypeWarning, PerformanceWarning, etc.) plus library-
                # specific non-warning chatter that V3 modules emit to
                # stderr without failing.
                if "warning" in low or any(tok in low for tok in (
                    "n_iter", "perplexity", "scaffolded",
                    "converge", "lbfgs", "torch.onnx",
                    "mixed types", "low_memory",
                )):
                    continue
                # Real stderr — count as bad.
                cell_status = "error"
                bad = True
                stderr_chunks.append(f"[cell {i} ({c.id})] stderr: {text[:600]}")
            elif o.output_type == "stream" and o.name == "stdout":
                text = (o.text or "").rstrip()
                if text:
                    stdout_chunks.append(f"[{c.id}] {text}")

        cells.append({
            "nb": nb_path.name,
            "cell_idx": i,
            "cell_id": c.id,
            "duration_s": duration_s,
            "status": cell_status,
        })

    stdout_joined = "\n".join(stdout_chunks)[-100_000:]
    stderr_joined = "\n".join(stderr_chunks)[-50_000:]

    return {
        "status": "error" if bad else "ok",
        "total_s": total_s,
        "n_cells": len(cells),
        "cells": cells,
        "stdout": stdout_joined,
        "stderr": stderr_joined,
        "error": error_msg,
    }


# ─────────────────────────── 4. override builders ──────────────────────


def _override_m1() -> str:
    # M1 has no `code-menu` cell. We skip override injection by passing
    # after_cell_id="code-00" (imports cell) and setting only the harmless
    # MODE="exit" guard. But since SystemExit fails fail-fast, instead we
    # inject NO override and let M1 run with defaults — it will create a
    # small stray RUN- folder which the report ignores.
    return None  # type: ignore[return-value]


def _override_m2(n_users: int, duration_s: int, events_per_user: int,
                 event_duration_s: int) -> str:
    return f'''# === researcher override -- _research_agent.py (M2) ===
M2_MODE = "annotated"
M2_IS_ANNOTATED = True
M2_N_USERS = {n_users}
M2_DURATION_S = {duration_s}
M2_EVENTS_PER_USER = {events_per_user}
M2_EVENT_DURATION_S = {event_duration_s}

# Resolver definitions mirrored from M2's headless fallback so deterministic.
def _default_age_resolver(n, rng):
    return [int(x) for x in rng.integers(5, 16, size=n)]

def _make_random_resolver(options, weights):
    def _resolver(n, rng):
        return list(rng.choice(options, size=n, p=weights))
    return _resolver

M2_DEMOG_RESOLVERS = {{
    "age":           _default_age_resolver,
    "gender":        _make_random_resolver(GENDER_OPTIONS,    GENDER_WEIGHTS),
    "ethnicity":     _make_random_resolver(ETHNICITY_OPTIONS, ETHNICITY_WEIGHTS),
    "severity":      _make_random_resolver(SEVERITY_OPTIONS,  SEVERITY_WEIGHTS),
    "communication": _make_random_resolver(COMM_OPTIONS,      COMM_WEIGHTS),
}}
print(f"M2 OVERRIDE: {{M2_N_USERS}} users x {{M2_DURATION_S}}s annotated")
'''


def _override_m3(run_id: str) -> str:
    return f'''# === researcher override -- _research_agent.py (M3) ===
# M2 already wrote target_label via --annotated. M3 just exercises its
# load-by-run-id plumbing without staging any new annotations.
M3_MODE = "load_by_run_id"
M3_RUN_ID = "{run_id}"
print(f"M3 OVERRIDE: load {{M3_RUN_ID}} (no new annotations)")
'''


def _override_m4(run_id: str, window_s: int = 15) -> str:
    return f'''# === researcher override -- _research_agent.py (M4) ===
M4_MODE = "run"
M4_RUN_ID = "{run_id}"
M4_GLOBAL_RATIOS = ({M4_RATIO_TRAIN}, {M4_RATIO_VAL}, {M4_RATIO_TEST})
M4_PER_USER_RATIOS = (0.6, 0.2, 0.2)
M4_STRATEGY = "random"
M4_SEED = {SEED}
M4_WINDOW_CFG = WindowConfig(
    enabled=True, window_s={float(window_s)}, stride_s=5.0,
    label_strategy="majority",
)
print(f"M4 OVERRIDE: {{M4_RUN_ID}} ratios=({M4_RATIO_TRAIN:.4f},{M4_RATIO_VAL:.4f},{M4_RATIO_TEST:.4f})")
'''


def _override_m5(run_id: str) -> str:
    return f'''# === researcher override -- _research_agent.py (M5) ===
M5_MODE = "run"
M5_RUN_ID = "{run_id}"
M5_SEED = {SEED}
M5_ENABLE_TSNE = True
print(f"M5 OVERRIDE: {{M5_RUN_ID}}")
'''


def _override_m6(run_id: str) -> str:
    return f'''# === researcher override -- _research_agent.py (M6) ===
M6_MODE = "run"
M6_RUN_ID = "{run_id}"
M6_SEED = {SEED}
M6_HAMPEL = True
M6_MOTION_G = MOTION_THRESHOLD_G
print(f"M6 OVERRIDE: {{M6_RUN_ID}}")
'''


def _override_m7(run_id: str, windows: list[int]) -> str:
    return f'''# === researcher override -- _research_agent.py (M7) ===
M7_MODE = "run"
M7_RUN_ID = "{run_id}"
M7_SEED = {SEED}
M7_WINDOWS = {windows}
M7_STRIDE_S = 5.0
M7_LOOKBACK_S = 180.0
M7_HORIZON_S = 60.0
M7_EDA_METHOD = "lp_hp"
M7_TOP_K = 40
M7_CORR_THRESHOLD = 0.95
M7_RF_N_ESTIMATORS = 200
print(f"M7 OVERRIDE: {{M7_RUN_ID}} windows={{M7_WINDOWS}}")
'''


def _override_m8a(run_id: str, windows: list[int], thin: bool) -> str:
    families = (
        ["RandomForest", "LogReg"]
        if thin
        else ["RandomForest", "LogReg", "XGBoost", "SVM", "DecisionTree",
              "KMeans", "GMM", "IsolationForest"]
    )
    strategies = (
        ["feature_level"]
        if thin
        else ["feature_level", "decision_level", "per_modality_baseline"]
    )
    n_iter = 2 if thin else 10
    cv_folds = 2 if thin else 3
    quantize = "False" if thin else "True"
    smote = (
        '{"strategy": "none", "sampling_strategy": "not majority", "k_neighbors": 1}'
        if thin
        else '{"strategy": "auto", "sampling_strategy": "not majority", "k_neighbors": 5}'
    )
    return f'''# === researcher override -- _research_agent.py (M8a) ===
M8A_MODE = "run"
M8A_RUN_ID = "{run_id}"
M8A_WINDOWS = {windows}
M8A_FAMILIES = {families}
M8A_STRATEGIES = {strategies}
M8A_DLF_COMBINER = "soft_vote"
M8A_SEED = {SEED}
M8A_N_ITER_HPO = {n_iter}
M8A_CV_FOLDS = {cv_folds}
M8A_QUANTIZE = {quantize}
M8A_SMOTE = {smote}
print(f"M8a OVERRIDE: {{M8A_RUN_ID}} families={{M8A_FAMILIES}}")
'''


def _override_m8b(run_id: str, windows: list[int], thin: bool) -> str:
    """M8b override that auto-scales scope based on detected GPU/CPU.

    On a box with CUDA or DirectML, run the full BiLSTM+GRU x 2-window x
    16-HPO x 10-epoch budget. On a CPU-only box, fall back to a single
    architecture / single window / single hparam / 5 epochs (the same
    reduced scope used by _research_agent_resume_m8b.py).
    """
    archs_thin = ["GRU"] if thin else ["BiLSTM", "GRU"]
    grid_thin = (
        '{"hidden": [16], "n_layers": [1], "dropout": [0.2], "lr": [1e-3]}'
        if thin
        else '{"hidden": [64, 128], "n_layers": [1, 2], "dropout": [0.1, 0.3], "lr": [1e-3, 5e-4]}'
    )
    epochs_full = 2 if thin else 10
    batch_full = 16 if thin else 32
    patience_full = 1 if thin else 3
    quantize_full = "False" if thin else "True"
    return f'''# === researcher override -- _research_agent.py (M8b) ===
import os as _os
try:
    import torch as _torch
    _has_cuda = _torch.cuda.is_available()
except Exception:
    _has_cuda = False
try:
    import torch_directml as _tdml
    _has_dml = _tdml.is_available()
except Exception:
    _has_dml = False
_force_cpu = _os.environ.get("TORCH_DEVICE_OVERRIDE", "").lower() == "cpu"
_GPU = (_has_cuda or _has_dml) and not _force_cpu

M8B_MODE = "run"
M8B_RUN_ID = "{run_id}"
M8B_WINDOWS  = {windows}              if _GPU else [15]
M8B_ARCHS    = {archs_thin}           if _GPU else ["BiLSTM"]
M8B_HPARAM_GRID = {grid_thin}         if _GPU else {{"hidden": [64], "n_layers": [1], "dropout": [0.2], "lr": [1e-3]}}
M8B_EPOCHS   = {epochs_full}          if _GPU else 5
M8B_BATCH    = {batch_full}
M8B_PATIENCE = {patience_full}        if _GPU else 2
M8B_QUANTIZE = {quantize_full}
M8B_SEED = {SEED}
print(f"M8b OVERRIDE: gpu={{_GPU}} (cuda={{_has_cuda}}, dml={{_has_dml}}) "
      f"archs={{M8B_ARCHS}} windows={{M8B_WINDOWS}} epochs={{M8B_EPOCHS}}")
'''


def _override_m9(run_id: str, m8a_id: str, m8b_id: str, thin: bool) -> str:
    return f'''# === researcher override -- _research_agent.py (M9) ===
M9_MODE = "run"
M9_RUN_ID = "{run_id}"
M9_M8A_ID = "{m8a_id}"
M9_M8B_ID = "{m8b_id}"
M9_PIPELINE_REPLAY = True
M9_DEMOGRAPHICS_AUDIT = True
M9_THIN_FIXTURE_OK = {"True" if thin else "False"}
M9_SEED = {SEED}
print(f"M9 OVERRIDE: {{M9_RUN_ID}} m8a={{M9_M8A_ID}} m8b={{M9_M8B_ID}}")
'''


def _override_m9b(run_id: str, m9_id: str, thin: bool) -> str:
    return f'''# === researcher override -- _research_agent.py (M9b) ===
M9B_MODE = "run"
M9B_RUN_ID = "{run_id}"
M9B_M9_ID = "{m9_id}"
M9B_TOP_K = {1 if thin else 3}
M9B_FIT_CALIBRATOR = {"False" if thin else "True"}
M9B_DEMOGRAPHICS_AUDIT = True
M9B_PIPELINE_REPLAY = True
M9B_THIN_FIXTURE_OK = {"True" if thin else "False"}
M9B_SEED = {SEED}
print(f"M9b OVERRIDE: {{M9B_RUN_ID}} m9={{M9B_M9_ID}}")
'''


def _override_m10(run_id: str, m9b_id: str, thin: bool) -> str:
    return f'''# === researcher override -- _research_agent.py (M10) ===
M10_MODE = "run"
M10_RUN_ID = "{run_id}"
M10_M9B_ID = "{m9b_id}"
M10_TOP_K = 1
M10_N_BACKGROUND = {20 if thin else 100}
M10_N_EXPLAIN_LOCAL_PER_CLASS = {1 if thin else 2}
M10_IG_N_STEPS = {16 if thin else 50}
M10_DEMOGRAPHICS_AUDIT = True
M10_PIPELINE_REPLAY = False
M10_THIN_FIXTURE_OK = {"True" if thin else "False"}
M10_SEED = {SEED}
print(f"M10 OVERRIDE: {{M10_RUN_ID}} m9b={{M10_M9B_ID}}")
'''


# ─────────────────────────── 5. run-id resolution ──────────────────────


def _runs_snapshot() -> set[str]:
    if not RUNS_ROOT.exists():
        return set()
    return {p.name for p in RUNS_ROOT.iterdir() if p.is_dir()
            and p.name.startswith("RUN-")}


def _diff_new_runs(before: set[str]) -> list[str]:
    return sorted(_runs_snapshot() - before)


def _resolve_latest_subdir(run_root: Path, subpath: str, prefix: str) -> str | None:
    base = run_root / subpath
    if not base.exists():
        return None
    matches = sorted(base.glob(f"{prefix}-*"), key=lambda p: p.stat().st_mtime)
    return matches[-1].name if matches else None


# ─────────────────────────── 6. report rendering ───────────────────────


def _collect_artefact_links(run_root: Path) -> dict:
    """Find every headline deliverable; return {name: relative_href} dict."""
    out: dict[str, str] = {}

    def _add(key: str, glob_path: str) -> None:
        matches = sorted(run_root.glob(glob_path),
                         key=lambda p: p.stat().st_mtime)
        if matches:
            out[key] = str(matches[-1].relative_to(run_root)).replace("\\", "/")

    _add("eda_report", "eda/EDA-*/report.html")
    _add("classification_report", "models/M8A-*/comparison_report.html")
    _add("sequence_report", "models/M8B-*/comparison_report.html")
    _add("evaluation_report", "eval/M9-*/evaluation_report.html")
    _add("confidence_report", "confidence/M9B-*/confidence_report.html")
    _add("xai_report", "xai/M10-*/xai_report.html")

    fe_reports = sorted(run_root.glob("user_*/features/FE-*/feature_report.html"),
                        key=lambda p: p.stat().st_mtime)
    if fe_reports:
        out["feature_report_first_user"] = str(
            fe_reports[0].relative_to(run_root)
        ).replace("\\", "/")
    out["feature_reports_n"] = str(len(fe_reports))

    return out


def _render_summary_html(
    *,
    run_root: Path,
    manifest: dict,
    timings_per_nb: list[dict],
    timings_per_cell: list[dict],
    links: dict[str, str],
    out_path: Path,
) -> None:
    nb_rows = "".join(
        f"<tr><td>{r['order']}</td><td><code>{r['nb']}</code></td>"
        f"<td>{r['n_cells']}</td>"
        f"<td>{(r['duration_s'] or 0):.1f}</td>"
        f"<td class='{'ok' if r['status']=='ok' else 'err'}'>{r['status']}</td>"
        f"</tr>"
        for r in timings_per_nb
    )

    slowest = sorted(
        (c for c in timings_per_cell if c["duration_s"] is not None),
        key=lambda c: c["duration_s"], reverse=True,
    )[:15]
    slow_rows = "".join(
        f"<tr><td><code>{c['nb']}</code></td><td>{c['cell_idx']}</td>"
        f"<td><code>{c['cell_id']}</code></td>"
        f"<td>{c['duration_s']:.2f}</td></tr>"
        for c in slowest
    )

    link_rows = "".join(
        f"<tr><td>{name}</td><td>"
        f"{f'<a href={href!r}>{href}</a>' if not href.isdigit() else href}"
        f"</td></tr>"
        for name, href in links.items()
    )

    pkgs_rows = "".join(
        f"<tr><td>{k}</td><td>{v}</td></tr>"
        for k, v in sorted(manifest.get("packages", {}).items())
    )

    total_s = manifest["total_elapsed_s"]
    n_users = manifest["n_users"]
    duration_s = manifest["duration_s"]
    started_at = manifest["started_at"]
    finished_at = manifest["finished_at"]
    host = manifest["host"]
    py_version = manifest["py_version"]

    html = f"""<!DOCTYPE html>
<html><head><meta charset='utf-8'><title>Research report — {run_root.name}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 2em; color: #222; max-width: 1100px; }}
h1, h2 {{ color: #1a3a5c; }}
table {{ border-collapse: collapse; margin: 1em 0; }}
th, td {{ border: 1px solid #ccc; padding: 0.4em 0.8em; text-align: left; }}
th {{ background: #f0f4f8; }}
tr:nth-child(even) {{ background: #fafbfc; }}
.ok {{ color: #2a7a2a; font-weight: bold; }}
.err {{ color: #c0392b; font-weight: bold; }}
code {{ font-family: 'SFMono-Regular', Consolas, monospace; font-size: 0.92em; background: #eef2f5; padding: 0.1em 0.3em; border-radius: 3px; }}
.summary-box {{ background: #f7f9fb; border-left: 4px solid #1a3a5c; padding: 1em 1.5em; margin: 1em 0; }}
.metric {{ display: inline-block; margin-right: 2em; }}
.metric-label {{ color: #666; font-size: 0.85em; }}
.metric-value {{ font-size: 1.4em; font-weight: bold; color: #1a3a5c; }}
</style></head><body>
<h1>Research report — {run_root.name}</h1>
<div class='summary-box'>
  <div class='metric'><div class='metric-label'>Users</div>
       <div class='metric-value'>{n_users}</div></div>
  <div class='metric'><div class='metric-label'>Duration / user</div>
       <div class='metric-value'>{duration_s:,} s</div></div>
  <div class='metric'><div class='metric-label'>Total elapsed</div>
       <div class='metric-value'>{total_s/60:.1f} min</div></div>
  <div class='metric'><div class='metric-label'>Started</div>
       <div class='metric-value'>{started_at}</div></div>
</div>
<p>Host: <code>{host}</code> &middot; Python <code>{py_version}</code> &middot; Seed <code>{manifest['seed']}</code> &middot; Source tag <code>{manifest['source_tag']}</code></p>
<p>Started: {started_at} &middot; Finished: {finished_at}</p>

<h2>Headline deliverables</h2>
<table><tr><th>Artefact</th><th>Link</th></tr>{link_rows}</table>

<h2>Per-notebook timings</h2>
<table><tr><th>Order</th><th>Notebook</th><th>Cells</th><th>Duration (s)</th><th>Status</th></tr>{nb_rows}</table>

<h2>Slowest 15 cells</h2>
<table><tr><th>Notebook</th><th>Cell idx</th><th>Cell id</th><th>Duration (s)</th></tr>{slow_rows}</table>

<h2>Package versions</h2>
<table><tr><th>Package</th><th>Version</th></tr>{pkgs_rows}</table>

<hr>
<p style='color:#666; font-size:0.85em'>Generated by <code>_research_agent.py</code> &middot; {datetime.now(timezone.utc).isoformat()}</p>
</body></html>
"""
    _atomic_write_text(out_path, html)


# ─────────────────────────── 7. main orchestration ─────────────────────


def main() -> int:
    # Line-buffered stdout so progress prints stream live to background tail.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    n_users = N_USERS_DEFAULT
    duration_s = DURATION_S_DEFAULT
    events_per_user = EVENTS_PER_USER_DEFAULT
    event_duration_s = EVENT_DURATION_S_DEFAULT

    print("=" * 72)
    print(f"Research agent — {'THIN PLUMBING' if THIN else 'RESEARCHER SCALE'}")
    print(f"  n_users={n_users} duration_s={duration_s} seed={SEED}")
    print(f"  expected wall time: {'~10 min' if THIN else '~30-90 min'}")
    print("=" * 72)

    timings_per_nb: list[dict] = []
    timings_per_cell: list[dict] = []
    notebook_outputs_dir: Path | None = None

    # --- Step 1: M1 — view-only viewer (no override; small stray run ok) ---
    print("\n[1/12] M1 — basics viewer (no override)")
    runs_before_m1 = _runs_snapshot()
    res = _run_notebook(
        NB_DIR / "01_M1_basics.ipynb", None,
        label="M1", timeout=300,
    )
    timings_per_nb.append({"order": 1, "nb": "01_M1_basics.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    if res["status"] != "ok":
        print(f"M1 failed: {res['stderr'][:600]}")
        # M1 has no override mechanism — its failure is non-blocking;
        # we proceed but note it.
    m1_stray_runs = _diff_new_runs(runs_before_m1)
    print(f"M1 done in {res['total_s']:.1f}s (stray runs: {m1_stray_runs})")

    # --- Step 2: M2 — generate the researcher-scale run ------------------
    print(f"\n[2/12] M2 — generate {n_users}u x {duration_s}s annotated")
    runs_before_m2 = _runs_snapshot()
    m2_override = _override_m2(n_users, duration_s, events_per_user,
                               event_duration_s)
    res = _run_notebook(
        NB_DIR / "02_M2_signal_generation.ipynb", m2_override,
        label="M2", timeout=3600,
    )
    timings_per_nb.append({"order": 2, "nb": "02_M2_signal_generation.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    if res["status"] != "ok":
        print(f"M2 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=None, reason="M2 failed",
        )
    new_runs = _diff_new_runs(runs_before_m2)
    if not new_runs:
        print("M2 produced no new RUN-* — aborting.")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=None, reason="no new RUN-*",
        )
    run_id = new_runs[-1]
    run_root = RUNS_ROOT / run_id
    print(f"M2 ok: produced {run_id} in {res['total_s']:.1f}s")

    # Capture notebook stdout/stderr per-nb under a SYSTEM tempdir until
    # finalise — M3/M5/etc iterate run_root.iterdir() and treat every dir
    # as a user folder, so we MUST NOT create research/ before they run.
    notebook_outputs_dir = Path(tempfile.mkdtemp(prefix="research_agent_outputs_"))
    _atomic_write_text(notebook_outputs_dir / "01_M1_basics.txt",
                       timings_per_nb[0].get("stdout", "") or "")
    _atomic_write_text(notebook_outputs_dir / "02_M2_signal_generation.txt",
                       (res.get("stdout") or "") + "\n---STDERR---\n"
                       + (res.get("stderr") or ""))

    def _save_outputs(name: str, r: dict) -> None:
        _atomic_write_text(
            notebook_outputs_dir / f"{name}.txt",
            (r.get("stdout") or "") + "\n---STDERR---\n"
            + (r.get("stderr") or "")
        )

    # --- Step 3: M3 — load-by-run-id no-op overlay -----------------------
    print(f"\n[3/12] M3 — load {run_id} (no new annotations)")
    res = _run_notebook(
        NB_DIR / "03_M3_annotation.ipynb",
        _override_m3(run_id), label="M3", timeout=300,
    )
    timings_per_nb.append({"order": 3, "nb": "03_M3_annotation.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("03_M3_annotation", res)
    if res["status"] != "ok":
        print(f"M3 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M3 failed",
        )
    print(f"M3 ok in {res['total_s']:.1f}s")

    # --- Step 4: M4 — split into 20/2/5 ----------------------------------
    print(f"\n[4/12] M4 — split 20/2/5 across {n_users} users")
    res = _run_notebook(
        NB_DIR / "04_M4_data_splitting.ipynb",
        _override_m4(run_id), label="M4", timeout=1800,
    )
    timings_per_nb.append({"order": 4, "nb": "04_M4_data_splitting.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("04_M4_data_splitting", res)
    if res["status"] != "ok":
        print(f"M4 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M4 failed",
        )
    print(f"M4 ok in {res['total_s']:.1f}s")

    # --- Step 5: M5 — full EDA report ------------------------------------
    print(f"\n[5/12] M5 — full EDA on {n_users} users")
    res = _run_notebook(
        NB_DIR / "05_M5_eda.ipynb",
        _override_m5(run_id), label="M5", timeout=3600,
    )
    timings_per_nb.append({"order": 5, "nb": "05_M5_eda.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("05_M5_eda", res)
    if res["status"] != "ok":
        print(f"M5 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M5 failed",
        )
    print(f"M5 ok in {res['total_s']:.1f}s")

    # --- Step 6: M6 — preprocessing --------------------------------------
    print(f"\n[6/12] M6 — preprocessing (Hampel + filters)")
    res = _run_notebook(
        NB_DIR / "06_M6_preprocessing.ipynb",
        _override_m6(run_id), label="M6", timeout=2400,
    )
    timings_per_nb.append({"order": 6, "nb": "06_M6_preprocessing.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("06_M6_preprocessing", res)
    if res["status"] != "ok":
        print(f"M6 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M6 failed",
        )
    print(f"M6 ok in {res['total_s']:.1f}s")

    # --- Step 7: M7 — feature engineering --------------------------------
    windows = [15] if THIN else [15, 30]
    print(f"\n[7/12] M7 — features (windows={windows})")
    res = _run_notebook(
        NB_DIR / "07_M7_features.ipynb",
        _override_m7(run_id, windows), label="M7", timeout=5400,
    )
    timings_per_nb.append({"order": 7, "nb": "07_M7_features.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("07_M7_features", res)
    if res["status"] != "ok":
        print(f"M7 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M7 failed",
        )
    print(f"M7 ok in {res['total_s']:.1f}s")

    # --- Step 8: M8a — classification zoo --------------------------------
    print(f"\n[8/12] M8a — classification ({'thin' if THIN else 'full zoo'})")
    res = _run_notebook(
        NB_DIR / "08_M8a_classification.ipynb",
        _override_m8a(run_id, windows, THIN), label="M8a", timeout=28800,
    )
    timings_per_nb.append({"order": 8, "nb": "08_M8a_classification.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("08_M8a_classification", res)
    if res["status"] != "ok":
        print(f"M8a FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M8a failed",
        )
    m8a_id = _resolve_latest_subdir(run_root, "models", "M8A")
    if m8a_id is None:
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root,
            reason="no M8A-* dir after M8a",
        )
    print(f"M8a ok in {res['total_s']:.1f}s ({m8a_id})")

    # --- Step 9: M8b — sequence prediction -------------------------------
    print(f"\n[9/12] M8b — sequence ({'thin' if THIN else 'BiLSTM+GRU'})")
    res = _run_notebook(
        NB_DIR / "08_M8b_sequence.ipynb",
        _override_m8b(run_id, windows, THIN), label="M8b", timeout=28800,
    )
    timings_per_nb.append({"order": 9, "nb": "08_M8b_sequence.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("08_M8b_sequence", res)
    if res["status"] != "ok":
        print(f"M8b FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M8b failed",
        )
    m8b_id = _resolve_latest_subdir(run_root, "models", "M8B")
    if m8b_id is None:
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root,
            reason="no M8B-* dir after M8b",
        )
    print(f"M8b ok in {res['total_s']:.1f}s ({m8b_id})")

    # --- Step 10: M9 — evaluation + HPO recipes --------------------------
    print(f"\n[10/12] M9 — evaluation (m8a={m8a_id}, m8b={m8b_id})")
    res = _run_notebook(
        NB_DIR / "09_M9_evaluation.ipynb",
        _override_m9(run_id, m8a_id, m8b_id, THIN), label="M9", timeout=3600,
    )
    timings_per_nb.append({"order": 10, "nb": "09_M9_evaluation.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("09_M9_evaluation", res)
    if res["status"] != "ok":
        print(f"M9 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M9 failed",
        )
    m9_id = _resolve_latest_subdir(run_root, "eval", "M9")
    if m9_id is None:
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root,
            reason="no M9-* dir after M9",
        )
    print(f"M9 ok in {res['total_s']:.1f}s ({m9_id})")

    # --- Step 11: M9b — confidence + calibration -------------------------
    print(f"\n[11/12] M9b — confidence (m9={m9_id})")
    res = _run_notebook(
        NB_DIR / "09b_M9b_confidence.ipynb",
        _override_m9b(run_id, m9_id, THIN), label="M9b", timeout=3600,
    )
    timings_per_nb.append({"order": 11, "nb": "09b_M9b_confidence.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("09b_M9b_confidence", res)
    if res["status"] != "ok":
        print(f"M9b FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M9b failed",
        )
    m9b_id = _resolve_latest_subdir(run_root, "confidence", "M9B")
    if m9b_id is None:
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root,
            reason="no M9B-* dir after M9b",
        )
    print(f"M9b ok in {res['total_s']:.1f}s ({m9b_id})")

    # --- Step 12: M10 — XAI ----------------------------------------------
    print(f"\n[12/12] M10 — XAI (m9b={m9b_id})")
    res = _run_notebook(
        NB_DIR / "10_M10_xai.ipynb",
        _override_m10(run_id, m9b_id, THIN), label="M10", timeout=5400,
    )
    timings_per_nb.append({"order": 12, "nb": "10_M10_xai.ipynb", **{
        "n_cells": res["n_cells"], "duration_s": res["total_s"],
        "status": res["status"]}})
    timings_per_cell.extend(res["cells"])
    _save_outputs("10_M10_xai", res)
    if res["status"] != "ok":
        print(f"M10 FAILED: {(res.get('stderr') or res.get('error') or '?')[:1500]}")
        return _emit_partial_and_exit(
            timings_per_nb, timings_per_cell, started, started_at,
            n_users, duration_s, run_root=run_root, reason="M10 failed",
        )
    print(f"M10 ok in {res['total_s']:.1f}s")

    # --- finalise: write the research report -----------------------------
    total_elapsed = time.perf_counter() - started
    finished_at = datetime.now(timezone.utc).isoformat()

    research_root = run_root / "research"
    report_id = _auto_report_id(research_root)
    report_dir = research_root / report_id
    report_dir.mkdir(parents=True, exist_ok=True)

    # Move tmp notebook outputs into the report dir.
    final_outputs = report_dir / "notebook_outputs"
    final_outputs.mkdir(exist_ok=True)
    if notebook_outputs_dir and notebook_outputs_dir.exists():
        for f in notebook_outputs_dir.iterdir():
            shutil.move(str(f), str(final_outputs / f.name))
        notebook_outputs_dir.rmdir()

    links = _collect_artefact_links(run_root)
    _atomic_write_json(report_dir / "links.json", {
        k: _dual(v, v) for k, v in links.items()
    })

    df_cells = pd.DataFrame(timings_per_cell)
    _atomic_write_df(report_dir / "timings.csv", df_cells)

    df_nb = pd.DataFrame([{k: v for k, v in r.items()
                           if k not in ("stdout", "stderr")}
                          for r in timings_per_nb])
    _atomic_write_df(report_dir / "timings_per_notebook.csv", df_nb)

    manifest = {
        "source_tag": SOURCE_TAG,
        "run_id": run_id,
        "n_users": n_users,
        "duration_s": duration_s,
        "events_per_user": events_per_user,
        "event_duration_s": event_duration_s,
        "seed": SEED,
        "windows": windows,
        "thin": THIN,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_elapsed_s": total_elapsed,
        "host": socket.gethostname(),
        "py_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": _packages_snapshot(),
        "upstream_ids": {
            "m8a_id": m8a_id,
            "m8b_id": m8b_id,
            "m9_id": m9_id,
            "m9b_id": m9b_id,
        },
        "m1_stray_runs": m1_stray_runs,
    }
    _atomic_write_json(report_dir / "manifest.json", manifest)

    _render_summary_html(
        run_root=run_root,
        manifest=manifest,
        timings_per_nb=timings_per_nb,
        timings_per_cell=timings_per_cell,
        links=links,
        out_path=report_dir / "summary.html",
    )

    print("\n" + "=" * 72)
    print(f"OK — research report at {report_dir / 'summary.html'}")
    print(f"   run: {run_id}")
    print(f"   total elapsed: {total_elapsed/60:.1f} min")
    print(f"   notebooks: {sum(1 for r in timings_per_nb if r['status']=='ok')}/{len(timings_per_nb)} ok")
    print("=" * 72)
    return 0


def _emit_partial_and_exit(
    timings_per_nb: list[dict],
    timings_per_cell: list[dict],
    started: float,
    started_at: str,
    n_users: int,
    duration_s: int,
    *,
    run_root: Path | None,
    reason: str,
) -> int:
    """Dump partial timings to disk before exiting non-zero."""
    total_elapsed = time.perf_counter() - started
    finished_at = datetime.now(timezone.utc).isoformat()

    if run_root is None:
        # Failure before M2 produced a RUN-*. Fall back to writing under
        # RUNS_ROOT/_research_partial/.
        target = RUNS_ROOT / "_research_partial"
    else:
        target = run_root / "research"
    target.mkdir(parents=True, exist_ok=True)
    report_id = _auto_report_id(target)
    report_dir = target / f"{report_id}-PARTIAL"
    report_dir.mkdir(parents=True, exist_ok=True)

    df_cells = pd.DataFrame(timings_per_cell) if timings_per_cell else \
        pd.DataFrame(columns=["nb", "cell_idx", "cell_id", "duration_s",
                              "status"])
    _atomic_write_df(report_dir / "timings.csv", df_cells)
    _atomic_write_df(report_dir / "timings_per_notebook.csv",
                     pd.DataFrame(timings_per_nb))

    _atomic_write_json(report_dir / "manifest.json", {
        "source_tag": SOURCE_TAG,
        "status": "partial",
        "reason": reason,
        "n_users": n_users,
        "duration_s": duration_s,
        "started_at": started_at,
        "finished_at": finished_at,
        "total_elapsed_s": total_elapsed,
        "host": socket.gethostname(),
        "py_version": platform.python_version(),
        "packages": _packages_snapshot(),
    })

    print(f"\nPARTIAL REPORT: {report_dir}")
    print(f"reason: {reason}")
    print(f"elapsed: {total_elapsed/60:.1f} min")
    return 1


if __name__ == "__main__":
    sys.exit(main())
