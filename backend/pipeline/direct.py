"""Headless notebook executor — run a module by exec'ing its builder cells.

This is the missing piece for direct-call CLIs: it runs a module end-to-end
without nbclient (no Jupyter kernel startup) by exec'ing each `CODE_*`
string from the matching builder into a shared namespace, in the same
order the notebook's `build()` lists them.

Key differences from nbclient:
  - No kernel boot (~5s saved per call)
  - No JSON marshalling between cells
  - Runs in the parent process — easier debugging (errors show real Python
    tracebacks, not opaque kernel-died messages)

Key similarity:
  - Same cell-execution semantics: each cell sees globals set by previous
    cells; per-cell side effects accumulate in a shared dict (the namespace)
  - Same module orchestration that the notebook does

Usage:
    from backend.pipeline.direct import run_module_in_process
    ns = run_module_in_process(
        "m9",
        run_id="RUN-XXX",
        m8a_id="M8A-XXX",
        m8b_id="M8B-XXX",
    )
    # ns contains every global the notebook would have at end-of-execution.
    # Manifest typically at ns['_<module>_save_report'].
"""
from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Any


_BACKEND = Path(__file__).resolve().parent.parent
_NB_DIR = _BACKEND / "notebooks"


@contextlib.contextmanager
def _chdir(target: Path):
    """Temporarily chdir to `target`, restore on exit. Notebooks assume
    backend/ is CWD (so `RUNS_ROOT = Path("data/runs")` resolves correctly)."""
    prev = Path.cwd()
    os.chdir(target)
    try:
        yield
    finally:
        os.chdir(prev)


# Cells that prompt for user input via ipywidgets — skipped when running
# headless (the menu-fallback cell handles that path inside the notebook
# but only when M*_MODE is None; we set the menu globals explicitly so
# both menu cells become no-ops).
_INTERACTIVE_CELLS = ("CODE_MENU", "CODE_MENU_FALLBACK")


# Per-module cell execution order. Pulled by inspecting `build()` in each
# builder. Notebook orchestration cells (CODE_LOAD, CODE_TRAIN_*, etc.) are
# included; CODE_VERIFY is included for parity with nbclient runs.
_CELL_ORDER: dict[str, list[str]] = {
    "m3": [
        "CODE_SETUP", "CODE_CONSTANTS", "CODE_HELPERS",
        "CODE_LOAD", "CODE_ELIGIBILITY", "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m4": [
        "CODE_SETUP", "CODE_HELPERS",
        "CODE_LOAD", "CODE_ELIGIBILITY",
        "CODE_GLOBAL", "CODE_PER_USER", "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m5": [
        "CODE_SETUP", "CODE_HELPERS_STATS", "CODE_HELPERS_VIZ",
        "CODE_HELPERS_NARRATIVE", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_ELIGIBILITY",
    ],
    "m6": [
        "CODE_SETUP", "CODE_HELPERS_CLEAN", "CODE_HELPERS_PIPELINE",
        "CODE_HELPERS_COMBINE", "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_ELIGIBILITY", "CODE_CLEAN", "CODE_QC",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m7": [
        "CODE_SETUP",
        "CODE_HELPERS_FEATURES_EDA", "CODE_HELPERS_FEATURES_HR",
        "CODE_HELPERS_FEATURES_ST_ACC_RR", "CODE_HELPERS_FEATURES_CROSS",
        "CODE_HELPERS_WINDOWING", "CODE_HELPERS_AGGREGATE",
        "CODE_HELPERS_SELECTION", "CODE_HELPERS_SEQUENCE",
        "CODE_HELPERS_FUSION", "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_ELIGIBILITY", "CODE_EXTRACT",
        "CODE_SELECT", "CODE_FUSION", "CODE_SEQUENCE",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m8a": [
        "CODE_SETUP", "CODE_HELPERS_IO", "CODE_HELPERS_DATA",
        "CODE_HELPERS_SMOTE", "CODE_HELPERS_DEVICE", "CODE_HELPERS_PIPELINE",
        "CODE_HELPERS_UNSUPERVISED", "CODE_HELPERS_HPO",
        "CODE_HELPERS_FUSION", "CODE_HELPERS_METRICS",
        "CODE_HELPERS_EXPORT", "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_ELIGIBILITY",
        "CODE_TRAIN_FLF", "CODE_TRAIN_DLF", "CODE_TRAIN_PER_MOD",
        "CODE_EDGE_EXPORT", "CODE_ASSEMBLE_REPORT",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m8b": [
        "CODE_SETUP", "CODE_HELPERS_IO", "CODE_HELPERS_DATA",
        "CODE_HELPERS_MODELS", "CODE_HELPERS_DEVICE", "CODE_HELPERS_TRAIN",
        "CODE_HELPERS_METRICS", "CODE_HELPERS_EXPORT",
        "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_ELIGIBILITY",
        "CODE_TRAIN_LOOP", "CODE_TEST_EVAL",
        "CODE_EDGE_EXPORT", "CODE_ASSEMBLE_REPORT",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m9": [
        "CODE_SETUP", "CODE_HELPERS_IO", "CODE_HELPERS_LOAD",
        "CODE_HELPERS_DEVICE", "CODE_HELPERS_REPLAY",
        "CODE_HELPERS_INFERENCE", "CODE_HELPERS_METRICS",
        "CODE_HELPERS_FAIRNESS", "CODE_HELPERS_COMPARISON",
        "CODE_HELPERS_HPO", "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_REPLAY",
        "CODE_EVAL_M8A", "CODE_EVAL_M8B",
        "CODE_FAIRNESS", "CODE_COMPARE", "CODE_HPO_RECOMMEND",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m9b": [
        "CODE_SETUP", "CODE_HELPERS_IO", "CODE_HELPERS_LOAD",
        "CODE_HELPERS_DEVICE", "CODE_HELPERS_REPLAY",
        "CODE_HELPERS_INFERENCE", "CODE_HELPERS_BEST",
        "CODE_HELPERS_CONFIDENCE", "CODE_HELPERS_CALIBRATION",
        "CODE_HELPERS_COVERAGE", "CODE_HELPERS_CALIBRATOR",
        "CODE_HELPERS_FAIRNESS", "CODE_HELPERS_RECOMMEND",
        "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_FEATURES_INFERENCE",
        "CODE_CONFIDENCE_CALIBRATION", "CODE_COVERAGE",
        "CODE_FAIRNESS", "CODE_RECOMMENDATIONS",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    "m10": [
        "CODE_SETUP", "CODE_HELPERS_IO", "CODE_HELPERS_LOAD",
        "CODE_HELPERS_DEVICE", "CODE_HELPERS_FEATURES",
        "CODE_HELPERS_EXPL_TAB", "CODE_HELPERS_EXPL_SEQ",
        "CODE_HELPERS_AGGREGATE", "CODE_HELPERS_TEMPORAL",
        "CODE_HELPERS_LOCAL", "CODE_HELPERS_FAIRNESS",
        "CODE_HELPERS_FLAGS", "CODE_HELPERS_VIZ", "CODE_HELPERS_REPORT",
        "CODE_LOAD", "CODE_FEATURES_INFERENCE",
        "CODE_AGGREGATE", "CODE_LOCAL",
        "CODE_FAIRNESS", "CODE_FLAGS",
        "CODE_FINALISE", "CODE_VERIFY",
    ],
    # M2 has no builder file; handled separately by nbclient.
}


# Per-module menu-global mapping: which env vars / kwargs map to what.
# The function signature accepts kwargs; we translate to the M*_*
# global names the notebook expects.
_MENU_GLOBALS_MAP: dict[str, dict[str, str]] = {
    "m3": {
        "run_id": "M3_RUN_ID", "mode": "M3_MODE",
    },
    "m4": {
        "run_id": "M4_RUN_ID", "mode": "M4_MODE",
        "global_ratios": "M4_GLOBAL_RATIOS",
        "per_user_ratios": "M4_PER_USER_RATIOS",
        "strategy": "M4_STRATEGY", "seed": "M4_SEED",
        "window_cfg": "M4_WINDOW_CFG",
    },
    "m5": {
        "run_id": "M5_RUN_ID", "mode": "M5_MODE",
        "seed": "M5_SEED", "enable_tsne": "M5_ENABLE_TSNE",
    },
    "m6": {
        "run_id": "M6_RUN_ID", "mode": "M6_MODE",
        "seed": "M6_SEED", "hampel": "M6_HAMPEL",
        "motion_g": "M6_MOTION_G",
    },
    "m7": {
        "run_id": "M7_RUN_ID", "mode": "M7_MODE",
        "seed": "M7_SEED", "windows": "M7_WINDOWS",
        "stride_s": "M7_STRIDE_S", "lookback_s": "M7_LOOKBACK_S",
        "horizon_s": "M7_HORIZON_S", "eda_method": "M7_EDA_METHOD",
        "top_k": "M7_TOP_K", "corr_threshold": "M7_CORR_THRESHOLD",
        "rf_n_estimators": "M7_RF_N_ESTIMATORS",
    },
    "m8a": {
        "run_id": "M8A_RUN_ID", "mode": "M8A_MODE",
        "windows": "M8A_WINDOWS", "families": "M8A_FAMILIES",
        "strategies": "M8A_STRATEGIES",
        "dlf_combiner": "M8A_DLF_COMBINER", "seed": "M8A_SEED",
        "n_iter_hpo": "M8A_N_ITER_HPO", "cv_folds": "M8A_CV_FOLDS",
        "quantize": "M8A_QUANTIZE", "smote": "M8A_SMOTE",
    },
    "m8b": {
        "run_id": "M8B_RUN_ID", "mode": "M8B_MODE",
        "windows": "M8B_WINDOWS", "archs": "M8B_ARCHS",
        "hparam_grid": "M8B_HPARAM_GRID", "epochs": "M8B_EPOCHS",
        "batch": "M8B_BATCH", "patience": "M8B_PATIENCE",
        "quantize": "M8B_QUANTIZE", "seed": "M8B_SEED",
    },
    "m9": {
        "run_id": "M9_RUN_ID", "mode": "M9_MODE",
        "m8a_id": "M9_M8A_ID", "m8b_id": "M9_M8B_ID",
        "pipeline_replay": "M9_PIPELINE_REPLAY",
        "demographics_audit": "M9_DEMOGRAPHICS_AUDIT",
        "thin_fixture_ok": "M9_THIN_FIXTURE_OK", "seed": "M9_SEED",
    },
    "m9b": {
        "run_id": "M9B_RUN_ID", "mode": "M9B_MODE",
        "m9_id": "M9B_M9_ID",
        "top_k": "M9B_TOP_K",
        "fit_calibrator": "M9B_FIT_CALIBRATOR",
        "demographics_audit": "M9B_DEMOGRAPHICS_AUDIT",
        "pipeline_replay": "M9B_PIPELINE_REPLAY",
        "thin_fixture_ok": "M9B_THIN_FIXTURE_OK", "seed": "M9B_SEED",
    },
    "m10": {
        "run_id": "M10_RUN_ID", "mode": "M10_MODE",
        "m9b_id": "M10_M9B_ID",
        "top_k": "M10_TOP_K",
        "n_background": "M10_N_BACKGROUND",
        "n_explain_local_per_class": "M10_N_EXPLAIN_LOCAL_PER_CLASS",
        "ig_n_steps": "M10_IG_N_STEPS",
        "demographics_audit": "M10_DEMOGRAPHICS_AUDIT",
        "pipeline_replay": "M10_PIPELINE_REPLAY",
        "thin_fixture_ok": "M10_THIN_FIXTURE_OK", "seed": "M10_SEED",
    },
}


def _load_builder(module_name: str):
    """Import _build_<module>_notebook.py as a fresh module."""
    bp = _NB_DIR / f"_build_{module_name}_notebook.py"
    if not bp.exists():
        raise FileNotFoundError(bp)
    spec = importlib.util.spec_from_file_location(f"_b_{module_name}_direct", bp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _strip_ipython_artefacts(src: str) -> str:
    """Remove IPython magics (`%`, `!`) which are syntax errors in plain Python."""
    out_lines = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith("%") or s.startswith("!"):
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


_NOTEBOOK_ONLY_IMPORT_PATTERNS = [
    re.compile(r"^\s*import\s+ipywidgets(\s+as\s+\w+)?\s*$"),
    re.compile(r"^\s*from\s+IPython(\.|\s+).*$"),
    re.compile(r"^\s*from\s+ipywidgets\b.*$"),
]


def _stub_notebook_only_imports(src: str) -> str:
    """Replace `import ipywidgets`, `from IPython.display import ...` with stubs.

    The stubs let the rest of the cell parse + run; widget construction
    becomes a no-op (returns None / objects that swallow method calls)
    so headless execution proceeds without a Jupyter UI.
    """
    out_lines = []
    for line in src.splitlines():
        replaced = False
        for pat in _NOTEBOOK_ONLY_IMPORT_PATTERNS:
            if pat.match(line):
                replaced = True
                break
        if replaced:
            # Drop the import — the namespace already has stubs (injected
            # at the start of run_module_in_process).
            continue
        out_lines.append(line)
    return "\n".join(out_lines)


class _StubWidgets:
    """No-op stub for ipywidgets — every attribute access returns more stub.

    Lets cells like `widgets.IntSlider(value=5)` run without crashing in
    a headless context. The returned stub also swallows attribute reads
    (e.g. `slider.value`) by returning another stub. Cells that interact
    with widget state typically only do so inside button callbacks that
    headless execution skips.
    """
    def __getattr__(self, _name):
        return _StubWidgets()

    def __call__(self, *_a, **_kw):
        return _StubWidgets()

    def __bool__(self):
        return False


def _build_namespace(module_name: str, menu_globals: dict[str, Any]) -> dict[str, Any]:
    """Build a fresh namespace pre-loaded with stubs for notebook-only objects.

    Also injects `M<N>_SKIPPED = False` so the orchestration cells don't
    short-circuit. The menu-fallback cell normally sets this; since we
    skip the menu cells (the caller passes explicit kwargs), we set it
    here directly.
    """
    # __name__ MUST be a key in sys.modules (e.g. "__main__") because
    # @dataclass introspection does sys.modules[cls.__module__].__dict__.
    # Using "__main__" guarantees that lookup succeeds.
    ns: dict[str, Any] = {"__name__": "__main__"}
    ns["widgets"] = _StubWidgets()
    ns["display"] = lambda *a, **k: None
    ns["clear_output"] = lambda *a, **k: None
    ns["HTML"] = lambda *a, **k: None
    # Module-level flags normally set by CODE_MENU_FALLBACK.
    ns[f"{module_name.upper()}_SKIPPED"] = False
    # Also set the lower-case `_skipped` flag some builders use.
    ns[f"{module_name.upper()}_MODE"] = menu_globals.get(
        f"{module_name.upper()}_MODE", "run"
    )
    ns.update(menu_globals)
    return ns


def run_module_in_process(
    module_name: str,
    *,
    verbose: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run a module end-to-end by exec'ing its builder cells in sequence.

    `kwargs` map to the module's `M*_*` menu globals via `_MENU_GLOBALS_MAP`.
    Unrecognised kwargs are passed through verbatim (kwarg name treated as
    the global name) — useful for advanced overrides not in the standard map.

    Returns the post-execution namespace dict. The output manifest typically
    sits at `ns['_<module>_save_report']`.
    """
    if module_name not in _CELL_ORDER:
        raise ValueError(f"Unknown module {module_name!r}. "
                         f"Known: {sorted(_CELL_ORDER)}")

    # Translate kwargs -> menu globals.
    mapping = _MENU_GLOBALS_MAP.get(module_name, {})
    menu_globals: dict[str, Any] = {}
    for k, v in kwargs.items():
        target = mapping.get(k, k)
        menu_globals[target] = v

    builder = _load_builder(module_name)
    ns = _build_namespace(module_name, menu_globals)

    cell_order = _CELL_ORDER[module_name]
    # Notebooks assume CWD = backend/ so `RUNS_ROOT = Path("data/runs")`
    # resolves correctly. Chdir for the duration of the run.
    with _chdir(_BACKEND):
        for cell_name in cell_order:
            if cell_name in _INTERACTIVE_CELLS:
                continue
            src = getattr(builder, cell_name, None)
            if src is None:
                if verbose:
                    print(f"  [skip] {cell_name} (not defined in builder)")
                continue
            if not isinstance(src, str):
                continue
            src = _strip_ipython_artefacts(src)
            src = _stub_notebook_only_imports(src)
            if verbose:
                print(f"  [exec] {module_name}.{cell_name} ({len(src)} chars)")
            try:
                code = compile(src, f"<{module_name}.{cell_name}>", "exec")
                exec(code, ns)
            except Exception as ex:
                print(f"  ERROR exec'ing {module_name}.{cell_name}: "
                      f"{type(ex).__name__}: {ex}", file=sys.stderr)
                raise

    return ns
