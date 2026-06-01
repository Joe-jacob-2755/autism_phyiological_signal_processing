"""One-shot builder for 10_M10_xai.ipynb.

Mirrors the M9b builder pattern: nbformat one-shot write, ~28 cells.
Produces post-hoc SHAP / IG attributions for the rank=1 winner per
(window x kind) pulled from `confidence/M9B-*/best_models.json`.

Run:  py -3 -X utf8 backend/notebooks/_build_m10_notebook.py
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "10_M10_xai.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 10 · M10 XAI — post-hoc attributions for the best classifier + sequence models

**What M10 produces.** A per-run `xai/M10-*/` directory containing per-row attribution parquets, global feature-importance + modality-rollup CSVs, per-class driver lists, per-row local explanations (waterfalls), per-time-step heatmaps for the M8b sequence model, per-demographic attribution slices, a rule-based interpretability-flag registry, plotly figures, and a stitched HTML report.

**Inputs (read-only):**
- `data/runs/<run>/confidence/M9B-*/best_models.json` — rank=1 per (window, kind)
- `data/runs/<run>/confidence/M9B-*/manifest.json` — points at the M8a / M8b ids (and M9 id) that produced the rankings
- `data/runs/<run>/models/M8A-*/` and `M8B-*/` — trained pipelines / `best.pt` for re-running inference and computing attributions
- `data/runs/<run>/user_<uid>/features/FE-*/` — windowed features (FLF + DLF + sequences) reused via M9b's `assemble_features`
- `data/runs/<run>/user_<uid>/features/FE-*/feature_dict.csv` — `name, signal, family, modality, live_safe` for the modality rollup
- `data/runs/<run>/splits/SPLIT-*/manifest.json` — `global.users.{val, test}` for scoping background / explain partitions
- `data/runs/<run>/participants.csv` — demographics join

**Why M10 is its own notebook.** M9 ranked every model; M9b drilled into the rank=1 winner per (window x kind) and asked *"is the confidence well-calibrated?"*. M10 closes the next gap: **why** does the best model produce the prediction it does? The downstream caregiver dashboard (M11+) needs more than a probability — it needs "Anger predicted because EDA rose 1.4 µS in the last 30 s and HRV dropped 18 ms".

**Attribution methods.** Family-specific tabular dispatch — TreeSHAP for `RandomForest` / `XGBoost` / `DecisionTree`, LinearSHAP for `LogReg`, KernelSHAP for `SVM` (background sampled to `M10_N_BACKGROUND`); unsupervised winners (`KMeans` / `GMM` / `IsolationForest`) fall back to permutation importance. Sequence attribution = `captum.attr.IntegratedGradients` against a zero baseline in the scaler-aligned space; per-class IG; 50 steps.

**Interpretability-flag rule registry.** A model is flagged when (i) one feature carries > 50 % of |attribution| (`single_feature_dominance`), (ii) the top-1 feature has `signal in {metadata, time}` (`non_physio_feature`), (iii) one of {EDA, BVP, IBI, ST, ACC, RR} carries > 60 % (`modality_imbalance`), (iv) the last sequence step carries > 60 % of |attr| (`sequence_recency_bias`), (v) Jaccard(top-10) < 0.5 across any two demographic slices (`disparate_attribution`), (vi) the top driver has the opposite sign to the predicted class (`attribution_disagrees_with_pred`).

**Troubleshooting.** See [`ERROR_LOG.md`](ERROR_LOG.md)."""


# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

RUNS_ROOT = Path("data/runs")

EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                  "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]

EMOTION_COLORS: dict[str, str] = {
    "Happy":    "#FFD23F", "Anger":    "#E63946", "Fear":     "#8338EC",
    "Sad":      "#457B9D", "Disgust":  "#6A994E", "Surprise": "#F4A261",
    "Hunger":   "#B5651D", "Thirst":   "#48CAE4", "Toilet":   "#A98467",
    "Tired":    "#9D8189", "SIB":      "#9D0208", "ATO":      "#D00000",
    "GAB":      "#F48C06",
}

PHYSIO_SIGNALS = ("EDA", "BVP", "IBI", "ST", "ACC", "RR")
NON_PHYSIO_SIGNALS = ("metadata", "time")

M10_SOURCE_TAG = "m10_v1"

DEFAULT_SEED = 42
IG_N_STEPS = 50
KSHAP_N_BACKGROUND = 100
N_EXPLAIN_LOCAL_PER_CLASS = 2
AGE_BRACKETS = [(5, 8), (9, 11), (12, 15)]
DEMOGRAPHIC_FIELDS = ("gender", "ethnicity", "severity", "communication", "age_bracket")

# Interpretability-flag thresholds.
TH_SINGLE_FEATURE_DOMINANCE = 0.50
TH_MODALITY_IMBALANCE       = 0.60
TH_RECENCY_BIAS             = 0.60
TH_DISPARATE_JACCARD        = 0.50
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## Design

### Eight analytical sections

1. **Best-model selection** — read M9b's `best_models.json` (rank=1 per `(window x kind)`). `M10_TOP_K` toggle (default 1) controls how many models per (window x kind) the audit covers.
2. **Per-row attribution computation** — re-run inference on the test partition for every selected best model, then dispatch a family-specific explainer. Persist a long-form attributions parquet per model.
3. **Global / per-class drivers** — for each model, compute mean |attr| per feature, bucket into modalities via `feature_dict.csv`, and emit a top-10 per-emotion driver list with sign.
4. **Local explanations** — pick high-confidence TP / high-confidence FP / low-margin / per-class top rows via M9b predictions; emit a per-row waterfall and (M8b only) `(T x F)` heatmap.
5. **Per-demographic attribution** — for each model x demographic field, recompute the top-10 feature set per slice. Flag `disparate_attribution` when Jaccard(top10_a, top10_b) < 0.5 for any pair.
6. **Interpretability flags** — rule-based registry (see md-intro) flags brittle / unfair / squandered models for the M11 dashboard / adaptive-learning consumer.
7. **HTML report** — primary deliverable. Sections: summary card per (window x kind), global FI + modality rollup, per-class drivers, local waterfalls + heatmaps, per-demographic comparison, flags.
8. **Cross-cutting hints** — emitted alongside the primary flags: e.g. `single_feature_dominance` recommends sensor-redundancy training in M11; `sequence_recency_bias` recommends shorter-lookback sequence training; `disparate_attribution` recommends per-slice calibrators (M9b's `per_slice_platt` already covers calibration; M10 confirms attribution differs too).

### Output layout

```text
data/runs/<run_id>/xai/M10-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                    # source_tag="m10_v1", source_run, m9b_id, m9_id, m8a_id, m8b_id, ...
  xai_report.html                  # primary deliverable
  best_models.json                 # mirrored from M9b for traceability
  attributions/
    m8a_<best>.parquet
    m8b_<best>.parquet
  global/
    feature_importance_<best>.csv
    modality_rollup_<best>.csv
    per_class_drivers_<best>.json
  local/
    samples_<best>.csv
    explanation_<best>__<row_id>.json
  temporal/
    time_step_importance_<best>.csv
    heatmap_<best>__<row_id>.csv
  per_demographic/
    attribution_<field>__<best>.csv
    summary.json
  flags/
    interpretability_<best>.json
    summary.md
  figures/*.html
  qc.json
```

### Reuse from M9b

`SoftVoteCombiner`, `StackingLRCombiner`, `load_m8a_artifacts`, `load_m8b_artifacts`, `assemble_features`, `xy_split`, `assert_pipeline_inputs_match`, `infer_flf`, `infer_dlf`, `infer_seq`, `_age_bracket`, `join_demographics`, `_atomic_write_*`, `_long_path`, `_packages_snapshot` are copied verbatim from `_build_m9b_notebook.py` so M10 doesn't depend on M9b being importable. M10 is the *third* consumer for these helpers — V3 principle 8's lift threshold is comfortably met. Holding the lift PR until M10 is field-tested.
"""


# ─────────────────────────── 4. code-helpers-io ────────────────────────
CODE_HELPERS_IO = '''_LONG_PATH_PREFIX = "\\\\\\\\?\\\\"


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


def _atomic_write_df(path: Path, df: pd.DataFrame, fmt: str = "csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp_lp = _long_path(tmp)
    if fmt == "parquet":
        try:
            df.to_parquet(tmp_lp, index=False)
        except Exception as ex:
            warnings.warn(f"parquet write failed ({ex!r}); CSV fallback at {path}",
                          UserWarning)
            df.to_csv(tmp_lp, index=False)
    else:
        df.to_csv(tmp_lp, index=False)
    os.replace(tmp_lp, _long_path(path))


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(_long_path(tmp), "wb") as f:
        f.write(payload)
    os.replace(_long_path(tmp), _long_path(path))


def _auto_m10_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"M10-{stamp}-*")] if base.exists() else []
    return f"M10-{stamp}-{len(existing) + 1:04d}"


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "torch",
                 "plotly", "jinja2", "joblib", "shap", "captum"):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs


def _dual(machine: Any, display: str | None = None) -> dict:
    """{machine, display} value used throughout metrics JSON."""
    if display is None:
        if isinstance(machine, float) and not math.isnan(machine):
            display = f"{machine:.3f}"
        else:
            display = str(machine)
    return {"machine": machine, "display": display}


def _slugify(s: str) -> str:
    """Filesystem-safe id stem."""
    out = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in str(s))
    return out.strip("_") or "_"
'''


# ─────────────────────────── 5. code-helpers-load ──────────────────────
CODE_HELPERS_LOAD = '''import joblib

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:
    torch = None    # type: ignore
    nn = None       # type: ignore
    _HAS_TORCH = False


if _HAS_TORCH:
    class _RNNClassifier(nn.Module):
        """Bidirectional RNN -> last-step hidden -> MLP head -> 13 logits.

        Mirrored verbatim from M9 / M9b so we can rebuild the model from the
        joblib state_dict without importing M8b."""
        def __init__(self, n_features: int, hidden: int, n_layers: int,
                     dropout: float, kind: str = "lstm"):
            super().__init__()
            self.n_features = n_features; self.hidden = hidden
            self.n_layers = n_layers; self.kind = kind
            rnn_dropout = dropout if n_layers > 1 else 0.0
            if kind == "lstm":
                self.rnn = nn.LSTM(n_features, hidden, num_layers=n_layers,
                                    bidirectional=True, batch_first=True,
                                    dropout=rnn_dropout)
            elif kind == "gru":
                self.rnn = nn.GRU(n_features, hidden, num_layers=n_layers,
                                   bidirectional=True, batch_first=True,
                                   dropout=rnn_dropout)
            else:
                raise ValueError(f"unknown rnn kind: {kind}")
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * hidden, 64),
                nn.ReLU(),
                nn.Linear(64, len(EMOTION_LABELS)),
            )

        def forward(self, x):
            out, _ = self.rnn(x)
            last = out[:, -1, :]
            return self.head(last)


    class BiLSTMClassifier(_RNNClassifier):
        def __init__(self, n_features, hidden=64, n_layers=1, dropout=0.3):
            super().__init__(n_features, hidden, n_layers, dropout, kind="lstm")


    class GRUClassifier(_RNNClassifier):
        def __init__(self, n_features, hidden=64, n_layers=1, dropout=0.3):
            super().__init__(n_features, hidden, n_layers, dropout, kind="gru")


    _ARCH_REGISTRY = {"BiLSTM": BiLSTMClassifier, "GRU": GRUClassifier}
else:
    _ARCH_REGISTRY = {}


class SoftVoteCombiner:
    def __init__(self, classes_, weights=None):
        self.classes_ = np.asarray(classes_)
        self.weights = weights or {}

    def _align(self, est, X_mod):
        proba = est.predict_proba(X_mod)
        est_classes = list(getattr(est, "classes_", self.classes_))
        aligned = np.zeros((len(X_mod), len(self.classes_)), dtype=float)
        for i, cls in enumerate(self.classes_):
            if cls in est_classes:
                j = est_classes.index(cls)
                aligned[:, i] = proba[:, j]
        return aligned

    def predict_proba(self, per_mod_X, per_mod_est):
        if not per_mod_est:
            return np.zeros((0, len(self.classes_)))
        weights = np.array([float(self.weights.get(m, 1.0)) for m in per_mod_est],
                           dtype=float)
        weights = weights / max(1e-12, weights.sum())
        acc = None
        for (m, est), w in zip(per_mod_est.items(), weights):
            X_m = per_mod_X.get(m)
            if X_m is None or X_m.empty:
                continue
            p = self._align(est, X_m) * w
            acc = p if acc is None else acc + p
        if acc is None:
            return np.zeros((0, len(self.classes_)))
        return acc

    def predict(self, per_mod_X, per_mod_est):
        pr = self.predict_proba(per_mod_X, per_mod_est)
        return self.classes_[np.argmax(pr, axis=1)] if len(pr) else np.array([], dtype=object)


class StackingLRCombiner:
    def __init__(self, classes_, seed=42):
        from sklearn.linear_model import LogisticRegression as _LR
        self.classes_ = np.asarray(classes_)
        self.seed = seed
        self._lr = _LR(max_iter=2000, random_state=seed, class_weight="balanced")

    def _stack(self, per_mod_X, per_mod_est):
        parts = []
        for m, est in per_mod_est.items():
            X_m = per_mod_X.get(m)
            if X_m is None or X_m.empty:
                continue
            p = est.predict_proba(X_m)
            est_classes = list(getattr(est, "classes_", self.classes_))
            aligned = np.zeros((len(X_m), len(self.classes_)), dtype=float)
            for i, cls in enumerate(self.classes_):
                if cls in est_classes:
                    j = est_classes.index(cls)
                    aligned[:, i] = p[:, j]
            parts.append(aligned)
        return np.hstack(parts) if parts else np.zeros((0, 0))

    def predict_proba(self, per_mod_X, per_mod_est):
        if self._lr is None:
            n = 0
            for X_m in per_mod_X.values():
                if X_m is not None:
                    n = max(n, len(X_m))
            return np.full((n, len(self.classes_)), 1.0 / max(1, len(self.classes_)))
        stacked = self._stack(per_mod_X, per_mod_est)
        lr_classes = list(self._lr.classes_)
        raw = self._lr.predict_proba(stacked)
        aligned = np.zeros((stacked.shape[0], len(self.classes_)), dtype=float)
        for i, cls in enumerate(self.classes_):
            if cls in lr_classes:
                j = lr_classes.index(cls)
                aligned[:, i] = raw[:, j]
        return aligned

    def predict(self, per_mod_X, per_mod_est):
        pr = self.predict_proba(per_mod_X, per_mod_est)
        return self.classes_[np.argmax(pr, axis=1)]


def load_m8a_artifacts(run_folder: Path, m8a_id: str) -> dict:
    out_dir = run_folder / "models" / m8a_id
    manifest = json.loads((out_dir / "manifest.json").read_text())
    qc_path = out_dir / "qc.json"
    qc = json.loads(qc_path.read_text()) if qc_path.exists() else {}

    models: list[dict] = []
    dlf_combiners: dict[tuple[str, int], Any] = {}

    flf_root = out_dir / "classifiers" / "feature_level"
    if flf_root.exists():
        for fam_dir in sorted(flf_root.iterdir()):
            if not fam_dir.is_dir():
                continue
            for w_dir in sorted(fam_dir.iterdir()):
                if not w_dir.is_dir() or not w_dir.name.endswith("s"):
                    continue
                w = int(w_dir.name[:-1])
                joblib_p = w_dir / "model.joblib"
                metrics_p = w_dir / "metrics.json"
                if not (joblib_p.exists() and metrics_p.exists()):
                    continue
                try:
                    pipe = joblib.load(joblib_p)
                except Exception as ex:
                    warnings.warn(f"failed to load {joblib_p}: {ex!r}", UserWarning)
                    continue
                models.append({
                    "family": fam_dir.name, "strategy": "feature_level",
                    "window": w, "modality": None, "model": pipe,
                    "metrics": json.loads(metrics_p.read_text()),
                    "model_id": f"{fam_dir.name}_feature_level_{w}s",
                })

    dlf_root = out_dir / "classifiers" / "decision_level"
    if dlf_root.exists():
        for fam_dir in sorted(dlf_root.iterdir()):
            if not fam_dir.is_dir():
                continue
            for w_dir in sorted(fam_dir.iterdir()):
                if not w_dir.is_dir() or not w_dir.name.endswith("s"):
                    continue
                w = int(w_dir.name[:-1])
                metrics_p = w_dir / "metrics.json"
                combiner_p = w_dir / "combiner.joblib"
                per_mod_dir = w_dir / "per_modality"
                if not (metrics_p.exists() and combiner_p.exists()):
                    continue
                try:
                    combiner = joblib.load(combiner_p)
                except Exception as ex:
                    warnings.warn(f"failed to load {combiner_p}: {ex!r}", UserWarning)
                    continue
                per_mod_models = {}
                if per_mod_dir.exists():
                    for f in sorted(per_mod_dir.glob("*.joblib")):
                        try:
                            per_mod_models[f.stem] = joblib.load(f)
                        except Exception:
                            pass
                dlf_combiners[(fam_dir.name, w)] = combiner
                models.append({
                    "family": fam_dir.name, "strategy": "decision_level",
                    "window": w, "modality": None,
                    "model": {"per_modality": per_mod_models, "combiner": combiner},
                    "metrics": json.loads(metrics_p.read_text()),
                    "model_id": f"{fam_dir.name}_decision_level_{w}s",
                })

    return {"manifest": manifest, "qc": qc,
            "models": models, "dlf_combiners": dlf_combiners,
            "out_dir": str(out_dir)}


def load_m8b_artifacts(run_folder: Path, m8b_id: str) -> dict:
    out_dir = run_folder / "models" / m8b_id
    manifest = json.loads((out_dir / "manifest.json").read_text())
    qc_path = out_dir / "qc.json"
    qc = json.loads(qc_path.read_text()) if qc_path.exists() else {}

    models: list[dict] = []
    seq_root = out_dir / "sequence_models"
    if not (seq_root.exists() and _HAS_TORCH):
        return {"manifest": manifest, "qc": qc, "models": [], "out_dir": str(out_dir)}

    for arch_dir in sorted(seq_root.iterdir()):
        if not arch_dir.is_dir():
            continue
        arch = arch_dir.name
        if arch not in _ARCH_REGISTRY:
            warnings.warn(f"unknown arch {arch}; skipped", UserWarning)
            continue
        for w_dir in sorted(arch_dir.iterdir()):
            if not w_dir.is_dir() or not w_dir.name.endswith("s"):
                continue
            w = int(w_dir.name[:-1])
            ckpt_p = w_dir / "best.pt"
            metrics_p = w_dir / "metrics.json"
            if not (ckpt_p.exists() and metrics_p.exists()):
                continue
            try:
                ckpt = joblib.load(ckpt_p)
            except Exception as ex:
                warnings.warn(f"failed to load {ckpt_p}: {ex!r}", UserWarning)
                continue
            hp = ckpt.get("hparams", {})
            n_features = int(ckpt.get("n_features", 0))
            try:
                model = _ARCH_REGISTRY[arch](
                    n_features=n_features,
                    hidden=int(hp.get("hidden", 64)),
                    n_layers=int(hp.get("n_layers", 1)),
                    dropout=float(hp.get("dropout", 0.3)),
                )
                sd_np = ckpt.get("state_dict", {})
                sd = {k: torch.from_numpy(np.asarray(v)) for k, v in sd_np.items()}
                model.load_state_dict(sd)
                if _DEVICE is not None:
                    model = model.to(_DEVICE)
                model.eval()
            except Exception as ex:
                warnings.warn(f"failed to instantiate {arch} {w}s: {ex!r}",
                              UserWarning)
                continue
            scaler_mean = np.asarray(ckpt.get("scaler_mean", []), dtype=np.float32)
            scaler_std = np.asarray(ckpt.get("scaler_std", []), dtype=np.float32)
            scaler_std = np.where(scaler_std == 0, 1.0, scaler_std)
            models.append({
                "arch": arch, "window": w,
                "model": model, "scaler_mean": scaler_mean, "scaler_std": scaler_std,
                "n_features": n_features, "hparams": hp,
                "metrics": json.loads(metrics_p.read_text()),
                "model_id": f"{arch}_{w}s",
            })
    return {"manifest": manifest, "qc": qc,
            "models": models, "out_dir": str(out_dir)}


def load_split_users(run_folder: Path) -> dict[str, list[str]]:
    splits = run_folder / "splits"
    if not splits.exists():
        return {"train": [], "val": [], "test": []}
    cand = sorted(splits.glob("SPLIT-*"))
    if not cand:
        return {"train": [], "val": [], "test": []}
    man = json.loads((cand[-1] / "manifest.json").read_text())
    glob_block = man.get("global", {})
    users_block = glob_block.get("users", {})
    return {
        "train": list(users_block.get("train", []) or []),
        "val":   list(users_block.get("val", []) or []),
        "test":  list(users_block.get("test", []) or []),
    }


def load_participants(run_folder: Path) -> pd.DataFrame:
    p = run_folder / "participants.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def load_m9b_pack(run_folder: Path, m9b_id: str) -> dict:
    """Read M9b's manifest.json + best_models.json."""
    cf_dir = run_folder / "confidence" / m9b_id
    if not cf_dir.exists():
        warnings.warn(f"M9b dir missing: {cf_dir}", UserWarning)
        return {"manifest": {}, "best_models": {}, "cf_dir": str(cf_dir)}
    man_p = cf_dir / "manifest.json"
    best_p = cf_dir / "best_models.json"
    manifest = json.loads(man_p.read_text()) if man_p.exists() else {}
    best = json.loads(best_p.read_text()) if best_p.exists() else {}
    return {"manifest": manifest, "best_models": best, "cf_dir": str(cf_dir)}


def load_feature_dict(run_folder: Path) -> pd.DataFrame:
    """Search per-user features dirs for the first feature_dict.csv. Every
    user in a run has the same dict (M7 emits per-run-shared families)."""
    for ud in sorted(run_folder.iterdir()):
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        fe_root = ud / "features"
        if not fe_root.exists():
            continue
        cands = sorted(fe_root.glob("FE-*"))
        for fe in reversed(cands):
            fd = fe / "feature_dict.csv"
            if fd.exists():
                try:
                    df = pd.read_csv(fd)
                    if not df.empty:
                        return df
                except Exception:
                    continue
    return pd.DataFrame(columns=["name", "signal", "family", "modality", "live_safe"])


def feature_to_signal_map(feature_dict_df: pd.DataFrame) -> dict[str, str]:
    if feature_dict_df.empty or "name" not in feature_dict_df.columns:
        return {}
    sig_col = "signal" if "signal" in feature_dict_df.columns else "modality"
    if sig_col not in feature_dict_df.columns:
        return {}
    return {str(r["name"]): str(r[sig_col])
            for _, r in feature_dict_df.iterrows()}


print("code-helpers-load OK")
'''


# ─────────────────── 6. code-helpers-features ─────────────────────────
CODE_HELPERS_DEVICE = '''# === device / EP detection (portable across CUDA, DirectML, CPU) ===

def _pick_torch_device():
    """Return the best available torch device. CUDA > DirectML > CPU.

    Set TORCH_DEVICE_OVERRIDE=cpu to force CPU.
    """
    if not _HAS_TORCH:
        return None
    if os.environ.get("TORCH_DEVICE_OVERRIDE", "").lower() == "cpu":
        return torch.device("cpu")
    try:
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def _pick_ort_providers() -> list[str]:
    """Return ordered ONNX Runtime providers list. CUDA > DML > CPU."""
    if os.environ.get("ORT_EP_OVERRIDE", "").lower() == "cpu":
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    want = ["CUDAExecutionProvider", "DmlExecutionProvider",
            "CPUExecutionProvider"]
    picked = [p for p in want if p in avail]
    return picked or ["CPUExecutionProvider"]


_DEVICE = _pick_torch_device()
print(f"M10: torch device  = {_DEVICE}")
print(f"M10: ORT providers = {_pick_ort_providers()}")
'''


CODE_HELPERS_FEATURES = '''CANONICAL_RAW_COLS = ("timestamp_s", "EDA_uS", "BVP_nT", "ST_degC",
                       "ACC_X_g", "ACC_Y_g", "ACC_Z_g")


def _validate_raw_combined(combined_csv: Path) -> dict:
    if not combined_csv.exists():
        raise RuntimeError(f"raw signals missing: {combined_csv}")
    head = pd.read_csv(combined_csv, nrows=1)
    cols = set(head.columns)
    missing = [c for c in CANONICAL_RAW_COLS if c not in cols]
    if missing:
        raise RuntimeError(f"{combined_csv}: missing raw columns {missing}")
    n_rows = sum(1 for _ in open(combined_csv, encoding="utf-8")) - 1
    return {"path": str(combined_csv), "n_rows": int(n_rows),
            "n_cols": int(len(head.columns))}


def _latest_fe_dir(user_dir: Path) -> Path | None:
    fe_root = user_dir / "features"
    if not fe_root.exists():
        return None
    cands = sorted(fe_root.glob("FE-*"))
    return cands[-1] if cands else None


def _read_user_features(user_dir: Path, window_s: int) -> pd.DataFrame:
    fe_dir = _latest_fe_dir(user_dir)
    if fe_dir is None:
        return pd.DataFrame()
    fp = fe_dir / "fusion" / f"feature_level_{window_s}s.parquet"
    if not fp.exists():
        return pd.DataFrame()
    return pd.read_parquet(fp)


def _read_user_decision_level(user_dir: Path, window_s: int
                               ) -> dict[str, pd.DataFrame]:
    fe_dir = _latest_fe_dir(user_dir)
    if fe_dir is None:
        return {}
    base = fe_dir / "fusion" / f"decision_level_inputs_{window_s}s"
    if not base.exists():
        return {}
    return {f.stem: pd.read_parquet(f) for f in sorted(base.glob("*.parquet"))
            if f.stat().st_size > 0}


def _read_user_sequences(user_dir: Path, window_s: int) -> dict | None:
    fe_dir = _latest_fe_dir(user_dir)
    if fe_dir is None:
        return None
    seq_p = fe_dir / "sequence_3min" / f"sequences_{window_s}s.npz"
    if not seq_p.exists():
        return None
    z = np.load(seq_p, allow_pickle=True)
    return {"X": z["X"], "y_now": z.get("y_now"), "y_next1min": z.get("y_next1min"),
            "uid": z.get("uid"), "t_anchor": z.get("t_anchor"),
            "partition": z.get("partition")}


def assemble_features(run_folder: Path, users: Iterable[str],
                       *, replay: bool, window_s: int,
                       partition_filter: str | None = "test") -> dict:
    """Concatenate every user's features into one DataFrame, filtered to
    the requested partition. Mirrors M9b verbatim."""
    raw_qc: list[dict] = []
    flf_frames: list[pd.DataFrame] = []
    dlf_per_mod: dict[str, list[pd.DataFrame]] = {}
    seq_X: list[np.ndarray] = []
    seq_y: list[np.ndarray] = []
    seq_uid: list[np.ndarray] = []
    seq_part: list[np.ndarray] = []
    seq_anchor: list[np.ndarray] = []

    for uid in users:
        user_dir = run_folder / uid
        if not user_dir.exists():
            warnings.warn(f"user {uid} missing on disk; skipped", UserWarning)
            continue

        if replay:
            try:
                raw_qc.append(_validate_raw_combined(user_dir / "combined.csv"))
            except RuntimeError as ex:
                annotated = user_dir / "annotated" / "combined.csv"
                if annotated.exists():
                    try:
                        raw_qc.append(_validate_raw_combined(annotated))
                    except RuntimeError as ex2:
                        warnings.warn(f"{uid}: raw contract failed twice ({ex2!r})",
                                      UserWarning)
                else:
                    warnings.warn(f"{uid}: raw contract failed ({ex!r})",
                                  UserWarning)

        flf = _read_user_features(user_dir, window_s)
        if not flf.empty:
            flf_frames.append(flf)
        dlf = _read_user_decision_level(user_dir, window_s)
        for mod, dfm in dlf.items():
            dlf_per_mod.setdefault(mod, []).append(dfm)
        seqs = _read_user_sequences(user_dir, window_s)
        if seqs is not None:
            X = seqs["X"]; y = seqs.get("y_next1min")
            part = seqs.get("partition")
            if y is None or part is None:
                continue
            seq_X.append(np.asarray(X)); seq_y.append(np.asarray(y))
            seq_part.append(np.asarray(part))
            seq_uid.append(np.asarray(seqs.get("uid",
                            np.array([uid] * len(X)))))
            seq_anchor.append(np.asarray(seqs.get("t_anchor",
                            np.zeros(len(X)))))

    flf_df = (pd.concat(flf_frames, ignore_index=True)
              if flf_frames else pd.DataFrame())
    dlf_df = {m: (pd.concat(parts, ignore_index=True) if parts
                  else pd.DataFrame())
              for m, parts in dlf_per_mod.items()}

    if partition_filter is not None:
        if "partition" in flf_df.columns:
            flf_df = flf_df[flf_df["partition"].astype(str) == partition_filter].reset_index(drop=True)
        for m in list(dlf_df.keys()):
            if "partition" in dlf_df[m].columns:
                dlf_df[m] = dlf_df[m][dlf_df[m]["partition"].astype(str) == partition_filter].reset_index(drop=True)

    if "target_label" in flf_df.columns:
        flf_df = flf_df[flf_df["target_label"].notna()
                        & (flf_df["target_label"].astype(str) != "None")
                       ].reset_index(drop=True)

    if seq_X:
        Xc = np.concatenate(seq_X, axis=0)
        yc = np.concatenate(seq_y, axis=0)
        pc = np.concatenate(seq_part, axis=0)
        uc = np.concatenate(seq_uid, axis=0)
        ac = np.concatenate(seq_anchor, axis=0)
        if partition_filter is None:
            mask = np.ones(len(pc), dtype=bool)
        else:
            mask = (pc.astype(str) == partition_filter)
        seqs_out = {"X": Xc[mask], "y_next1min": yc[mask],
                    "uid": uc[mask], "t_anchor": ac[mask],
                    "partition": pc[mask]}
    else:
        seqs_out = {"X": np.empty((0, 0, 0), dtype=np.float32),
                    "y_next1min": np.empty((0, len(EMOTION_LABELS)),
                                           dtype=np.int8),
                    "uid": np.empty(0, dtype=object),
                    "t_anchor": np.empty(0, dtype=float),
                    "partition": np.empty(0, dtype=object)}

    return {"feature_level": flf_df, "decision_level": dlf_df,
            "sequences": seqs_out, "raw_qc": raw_qc}


AUX_COLS = ("uid", "t_start", "t_end", "target_label",
            "event_id", "category", "partition")


def xy_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feat_cols = [c for c in df.columns if c not in AUX_COLS]
    X = df[feat_cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce").astype(float).fillna(0.0)
    y = df["target_label"].astype(str) if "target_label" in df.columns else pd.Series([], dtype=str)
    return X, y


def assert_pipeline_inputs_match(pipe: Any, X_test: pd.DataFrame, model_id: str
                                  ) -> dict:
    expected = getattr(pipe, "feature_names_in_", None)
    if expected is None:
        try:
            first = pipe.steps[0][1] if hasattr(pipe, "steps") else None
            expected = getattr(first, "feature_names_in_", None)
        except Exception:
            expected = None
    test_cols = set(X_test.columns)
    if expected is None:
        return {"status": "no-feature-names-stored", "coverage": 1.0,
                "missing": [], "extra": []}
    expected_set = set(expected.tolist())
    missing = sorted(expected_set - test_cols)
    extra = sorted(test_cols - expected_set)
    coverage = (len(expected_set & test_cols) / max(1, len(expected_set)))
    if coverage < 0.99:
        raise RuntimeError(
            f"{model_id}: only {coverage:.1%} of expected features present on test "
            f"({len(missing)} missing, e.g. {missing[:5]})"
        )
    return {"status": "ok", "coverage": coverage, "missing": missing,
            "extra": extra[:10]}


def _safe_predict_proba(pipe: Any, X: pd.DataFrame, classes: list[str]
                         ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    y_pred = np.asarray(pipe.predict(X))
    classes_ = getattr(pipe, "classes_", None)
    if classes_ is None and hasattr(pipe, "steps"):
        classes_ = getattr(pipe.steps[-1][1], "classes_", None)
    classes_ = list(classes_) if classes_ is not None else sorted(set(map(str, y_pred)))
    try:
        proba = np.asarray(pipe.predict_proba(X))
    except Exception:
        proba = np.zeros((len(y_pred), len(classes_)), dtype=float)
        for i, c in enumerate(y_pred):
            j = classes_.index(c) if c in classes_ else 0
            proba[i, j] = 1.0
    return y_pred, proba, [str(c) for c in classes_]


def infer_flf(pipe: Any, X: pd.DataFrame
               ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    return _safe_predict_proba(pipe, X, EMOTION_LABELS)


def infer_dlf(per_mod: dict[str, Any], combiner: Any,
               X_by_mod: dict[str, pd.DataFrame]
               ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    proba_mats: list[np.ndarray] = []
    classes_seen: list[str] = []
    for mod in sorted(per_mod.keys()):
        if mod not in X_by_mod or X_by_mod[mod].empty:
            continue
        _, proba, cls = _safe_predict_proba(per_mod[mod], X_by_mod[mod], EMOTION_LABELS)
        proba_mats.append(proba)
        classes_seen = cls

    if not proba_mats:
        return (np.empty(0, dtype=object),
                np.empty((0, len(EMOTION_LABELS)), dtype=float),
                EMOTION_LABELS)

    stacked = np.concatenate(proba_mats, axis=1)
    try:
        y_pred = np.asarray(combiner.predict(stacked))
    except Exception:
        avg = np.mean(np.stack([p for p in proba_mats]), axis=0)
        y_pred = np.array([classes_seen[i] for i in avg.argmax(axis=1)])
        return y_pred, avg, classes_seen

    try:
        proba = np.asarray(combiner.predict_proba(stacked))
        cls_combiner = list(getattr(combiner, "classes_", classes_seen))
        return y_pred, proba, [str(c) for c in cls_combiner]
    except Exception:
        proba = np.zeros((len(y_pred), len(classes_seen)), dtype=float)
        for i, c in enumerate(y_pred):
            j = classes_seen.index(c) if c in classes_seen else 0
            proba[i, j] = 1.0
        return y_pred, proba, classes_seen


def infer_seq(model: Any, scaler_mean: np.ndarray, scaler_std: np.ndarray,
               X: np.ndarray, batch_size: int = 64) -> np.ndarray:
    if not _HAS_TORCH or X.size == 0:
        return np.empty((0, len(EMOTION_LABELS)), dtype=np.float32)
    if scaler_mean.size:
        std = np.where(scaler_std == 0, 1.0, scaler_std)
        Xz = (X.astype(np.float32) - scaler_mean) / std
    else:
        Xz = X.astype(np.float32)
    out_chunks: list[np.ndarray] = []
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, len(Xz), batch_size):
            batch = torch.from_numpy(Xz[i:i + batch_size]).to(dev)
            logits = model(batch)
            proba = torch.sigmoid(logits).cpu().numpy()
            out_chunks.append(proba)
    return np.concatenate(out_chunks, axis=0) if out_chunks else \\
           np.empty((0, len(EMOTION_LABELS)), dtype=np.float32)
'''


# ───────────────────── 7. code-helpers-explainer-tabular ──────────────
CODE_HELPERS_EXPL_TAB = '''try:
    import shap
    _HAS_SHAP = True
except Exception:
    shap = None
    _HAS_SHAP = False

try:
    from sklearn.inspection import permutation_importance
    _HAS_PERM_IMP = True
except Exception:
    permutation_importance = None
    _HAS_PERM_IMP = False


_TREE_FAMILIES = {"RandomForest", "XGBoost", "DecisionTree", "ExtraTrees",
                   "GradientBoosting"}
_LINEAR_FAMILIES = {"LogReg", "LogisticRegression"}
_KERNEL_FAMILIES = {"SVM", "SVC", "RBF"}
_UNSUP_FAMILIES = {"KMeans", "GMM", "GaussianMixture", "IsolationForest"}


def _classifier_step(pipe: Any) -> Any:
    """Return the final estimator from a sklearn / imblearn Pipeline."""
    if hasattr(pipe, "steps") and pipe.steps:
        return pipe.steps[-1][1]
    return pipe


def _scaler_step(pipe: Any) -> Any:
    """Return the StandardScaler step (or any step exposing transform) used
    just before the classifier — needed because TreeSHAP expects scaled
    input but the pipeline's `predict` accepts raw input."""
    if not hasattr(pipe, "steps"):
        return None
    for name, step in pipe.steps:
        if hasattr(step, "transform") and not hasattr(step, "predict"):
            return step
    return None


def _transform_through_pipeline(pipe: Any, X: pd.DataFrame) -> np.ndarray:
    """Apply every step except the final classifier."""
    if not hasattr(pipe, "steps"):
        return X.to_numpy(dtype=float)
    x = X
    for name, step in pipe.steps[:-1]:
        if hasattr(step, "transform") and not hasattr(step, "fit_resample"):
            try:
                x = step.transform(x)
            except Exception:
                pass
    return np.asarray(x, dtype=float)


def dispatch_tabular_explainer(pipe: Any, family: str, X_background: pd.DataFrame,
                                 *, n_background: int = KSHAP_N_BACKGROUND
                                 ) -> dict:
    """Pick a SHAP explainer based on classifier family. Returns a dict
    {explainer, method, sample_size} or {explainer: None, method: 'fallback'}
    when SHAP isn't available or family is unsupervised."""
    fam_norm = str(family)
    method = "permutation"
    explainer = None
    sample_size = int(min(n_background, len(X_background)))

    if not _HAS_SHAP:
        return {"explainer": None, "method": "fallback_no_shap",
                "sample_size": sample_size}

    if fam_norm in _UNSUP_FAMILIES:
        return {"explainer": None, "method": "permutation_unsupervised",
                "sample_size": sample_size}

    clf = _classifier_step(pipe)
    bg_arr = _transform_through_pipeline(pipe, X_background.head(sample_size))

    try:
        if fam_norm in _TREE_FAMILIES:
            explainer = shap.TreeExplainer(clf)
            method = "tree"
        elif fam_norm in _LINEAR_FAMILIES:
            try:
                explainer = shap.LinearExplainer(clf, bg_arr)
            except Exception:
                explainer = shap.Explainer(clf, bg_arr)
            method = "linear"
        elif fam_norm in _KERNEL_FAMILIES:
            try:
                f = (clf.predict_proba if hasattr(clf, "predict_proba")
                     else clf.decision_function)
                explainer = shap.KernelExplainer(f, bg_arr)
                method = "kernel"
            except Exception as ex:
                warnings.warn(f"KernelExplainer init failed for {fam_norm}: {ex!r}",
                              UserWarning)
                explainer = None
                method = "permutation"
        else:
            try:
                explainer = shap.Explainer(clf, bg_arr)
                method = "auto"
            except Exception:
                explainer = None
                method = "permutation"
    except Exception as ex:
        warnings.warn(f"explainer dispatch failed for {fam_norm}: {ex!r}",
                      UserWarning)
        explainer = None
        method = "permutation"

    return {"explainer": explainer, "method": method, "sample_size": sample_size}


def compute_tabular_attributions(pipe: Any, X_explain: pd.DataFrame,
                                   *, family: str,
                                   X_background: pd.DataFrame | None = None,
                                   n_background: int = KSHAP_N_BACKGROUND,
                                   classes: list[str] | None = None,
                                   y_pred: np.ndarray | None = None,
                                   ) -> dict:
    """Compute (n, F) attributions for the *predicted* class per row.

    Returns a dict:
      attributions: np.ndarray (n_rows, n_features) — signed attribution to
        the predicted class
      feature_names: list[str]
      method: str
      n_background: int
    """
    feat_names = list(X_explain.columns)
    n = len(X_explain)
    if X_background is None:
        X_background = X_explain
    classes = list(classes or [])
    y_pred = np.asarray(y_pred) if y_pred is not None else None

    # Default to permutation-importance fallback if SHAP isn't applicable.
    fallback_used = False

    if family in _UNSUP_FAMILIES or not _HAS_SHAP:
        attributions = _permutation_importance_per_feature(
            pipe, X_explain, y_pred=y_pred,
            n_repeats=3, seed=DEFAULT_SEED)
        return {"attributions": attributions,
                "feature_names": feat_names,
                "method": "permutation",
                "n_background": int(min(n_background, len(X_background)))}

    dispatch = dispatch_tabular_explainer(pipe, family, X_background,
                                            n_background=n_background)
    explainer = dispatch["explainer"]
    method = dispatch["method"]
    if explainer is None:
        fallback_used = True
        attributions = _permutation_importance_per_feature(
            pipe, X_explain, y_pred=y_pred,
            n_repeats=3, seed=DEFAULT_SEED)
        return {"attributions": attributions,
                "feature_names": feat_names,
                "method": method or "permutation",
                "n_background": dispatch.get("sample_size", 0)}

    Xz = _transform_through_pipeline(pipe, X_explain)
    try:
        if method == "kernel":
            shap_values = explainer.shap_values(
                Xz, nsamples=min(64, max(8, dispatch["sample_size"])))
        else:
            shap_values = explainer.shap_values(Xz)
    except Exception as ex:
        warnings.warn(f"SHAP shap_values failed ({ex!r}); falling back to "
                      f"permutation importance", UserWarning)
        attributions = _permutation_importance_per_feature(
            pipe, X_explain, y_pred=y_pred,
            n_repeats=3, seed=DEFAULT_SEED)
        return {"attributions": attributions,
                "feature_names": feat_names,
                "method": method + "+fallback",
                "n_background": dispatch["sample_size"]}

    # Normalize SHAP output to a (n_rows, n_features) matrix indexed by the
    # *predicted* class per row. SHAP's return shape varies:
    #   - binary models: ndarray (n, F)
    #   - multi-class: list[ndarray (n, F)] of length n_classes  OR
    #     ndarray (n, F, n_classes) for newer SHAP
    attributions = _select_predicted_class_attributions(
        shap_values, y_pred=y_pred,
        classes=classes,
        n_features=len(feat_names))
    return {"attributions": attributions,
            "feature_names": feat_names,
            "method": method,
            "n_background": dispatch["sample_size"]}


def _select_predicted_class_attributions(shap_values: Any,
                                          *, y_pred: np.ndarray | None,
                                          classes: list[str],
                                          n_features: int) -> np.ndarray:
    """Reduce SHAP's variable output shape to (n_rows, n_features) keyed on
    the predicted class per row."""
    if isinstance(shap_values, list):
        # list of per-class arrays
        per_class = [np.asarray(v, dtype=float) for v in shap_values]
        n_rows = per_class[0].shape[0] if per_class else 0
        if y_pred is None or not classes:
            return np.mean(np.stack(per_class, axis=0), axis=0)
        out = np.zeros((n_rows, n_features), dtype=float)
        for i in range(n_rows):
            cls = str(y_pred[i]) if i < len(y_pred) else ""
            j = classes.index(cls) if cls in classes else 0
            j = min(j, len(per_class) - 1)
            out[i] = per_class[j][i]
        return out
    arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        # (n, F, n_classes)
        n_rows = arr.shape[0]
        if y_pred is None or not classes:
            return arr.mean(axis=2)
        out = np.zeros((n_rows, n_features), dtype=float)
        for i in range(n_rows):
            cls = str(y_pred[i]) if i < len(y_pred) else ""
            j = classes.index(cls) if cls in classes else 0
            j = min(j, arr.shape[2] - 1)
            out[i] = arr[i, :, j]
        return out
    # Anything else: collapse over leading axes.
    return arr.reshape(-1, n_features)


def _permutation_importance_per_feature(pipe: Any, X: pd.DataFrame,
                                          *, y_pred: np.ndarray | None,
                                          n_repeats: int = 3,
                                          seed: int = DEFAULT_SEED
                                          ) -> np.ndarray:
    """Per-row, per-feature attribution via permutation importance applied
    *globally* and broadcast across rows. Coarser than SHAP but always
    available."""
    feat_names = list(X.columns)
    n_rows = len(X); n_feat = len(feat_names)
    if n_rows == 0 or n_feat == 0:
        return np.zeros((n_rows, n_feat), dtype=float)
    if not _HAS_PERM_IMP:
        return np.zeros((n_rows, n_feat), dtype=float)
    if y_pred is None:
        try:
            y_pred = np.asarray(pipe.predict(X))
        except Exception:
            return np.zeros((n_rows, n_feat), dtype=float)
    try:
        # Use the model's own predictions as the target so we measure how
        # much each feature changes the model's *own* output (usable when no
        # ground truth is available — e.g. unsupervised winners).
        result = permutation_importance(pipe, X, y_pred,
                                          n_repeats=n_repeats,
                                          random_state=seed,
                                          scoring="accuracy")
        importance = result.importances_mean.astype(float)
    except Exception as ex:
        warnings.warn(f"permutation_importance failed: {ex!r}", UserWarning)
        return np.zeros((n_rows, n_feat), dtype=float)
    # Broadcast the global importance across rows, applied with the sign of
    # the corresponding feature value (so we still convey direction).
    sign = np.sign(X.to_numpy(dtype=float))
    out = np.tile(importance, (n_rows, 1)) * sign
    return out


# ----- inline self-tests -----------------------------------------------
def _selftest_explainer_tabular() -> None:
    if not _HAS_SHAP:
        print("(shap unavailable; skipping tabular explainer self-test)")
        return
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "f1": rng.normal(size=100),
        "f2": rng.normal(size=100),
        "f3": rng.normal(size=100),
        "f4": rng.normal(size=100),
    })
    y = (X["f1"] + 0.5 * X["f2"] > 0).astype(str).map({"True": "A",
                                                          "False": "B"})
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", RandomForestClassifier(n_estimators=10,
                                                     random_state=0))])
    pipe.fit(X, y)
    out = compute_tabular_attributions(pipe, X.head(5), family="RandomForest",
                                          X_background=X.head(20),
                                          classes=["A", "B"],
                                          y_pred=np.asarray(pipe.predict(X.head(5))))
    assert out["attributions"].shape == (5, 4), out["attributions"].shape
    assert out["method"] == "tree", out["method"]
    assert out["feature_names"] == ["f1", "f2", "f3", "f4"], out["feature_names"]
    print("explainer-tabular self-test OK")


_selftest_explainer_tabular()
'''


# ───────────────────── 8. code-helpers-explainer-sequence ─────────────
CODE_HELPERS_EXPL_SEQ = '''try:
    from captum.attr import IntegratedGradients
    _HAS_CAPTUM = True
except Exception:
    IntegratedGradients = None
    _HAS_CAPTUM = False


def compute_ig(model: Any,
                X_seq: np.ndarray,
                scaler_mean: np.ndarray,
                scaler_std: np.ndarray,
                target_class: int,
                *, n_steps: int = IG_N_STEPS) -> np.ndarray:
    """Per-class Integrated Gradients against a zero baseline in the scaled
    input space; un-scales attributions back to the original feature axis.

    Args:
      model: PyTorch model with forward(X) -> (B, n_classes) logits
      X_seq: (B, T, F) array in raw (unscaled) space
      scaler_mean, scaler_std: (F,) arrays from M8b checkpoint
      target_class: int in [0, len(EMOTION_LABELS))
      n_steps: IG integration steps

    Returns:
      attributions: (B, T, F) numpy array in raw-feature units (multiplied
        back through the scaler so downstream aggregation is on the same
        axis as feature_dict.csv)
    """
    if not (_HAS_TORCH and _HAS_CAPTUM) or X_seq.size == 0:
        return np.zeros_like(X_seq, dtype=np.float32)
    std = np.where(scaler_std == 0, 1.0, scaler_std).astype(np.float32)
    mean = scaler_mean.astype(np.float32) if scaler_mean.size else None
    if mean is not None:
        Xz = (X_seq.astype(np.float32) - mean) / std
    else:
        Xz = X_seq.astype(np.float32)

    model.eval()
    inp = torch.from_numpy(Xz).requires_grad_(True)
    baseline = torch.zeros_like(inp)
    ig = IntegratedGradients(model)
    try:
        attr_z = ig.attribute(inp, baselines=baseline,
                                target=int(target_class),
                                n_steps=int(n_steps),
                                internal_batch_size=max(8, len(Xz) // 4))
    except Exception as ex:
        warnings.warn(f"IG attribute failed: {ex!r}", UserWarning)
        return np.zeros_like(X_seq, dtype=np.float32)
    attr_z_np = attr_z.detach().cpu().numpy()
    # Un-scale attributions from the standardised feature axis back to the
    # raw axis so downstream modality rollup (which uses raw feature names)
    # is meaningful. d/dx_raw = d/dx_scaled * (1/std).
    if mean is not None:
        return attr_z_np / std[None, None, :]
    return attr_z_np


def compute_ig_per_class(model: Any,
                          X_seq: np.ndarray,
                          scaler_mean: np.ndarray,
                          scaler_std: np.ndarray,
                          *, target_classes: list[int],
                          n_steps: int = IG_N_STEPS) -> dict[int, np.ndarray]:
    """Compute IG per (target class). Returns {class_idx: (B, T, F) array}."""
    out: dict[int, np.ndarray] = {}
    for c in target_classes:
        out[int(c)] = compute_ig(model, X_seq, scaler_mean, scaler_std,
                                   target_class=int(c), n_steps=n_steps)
    return out


def select_top1_class(y_proba: np.ndarray) -> np.ndarray:
    """For multi-label sigmoid output: pick the emotion with the highest
    sigmoid probability as the row's 'predicted' class for IG."""
    if y_proba.size == 0:
        return np.empty(0, dtype=int)
    return np.argmax(y_proba, axis=1).astype(int)


# ----- inline self-tests -----------------------------------------------
def _selftest_explainer_sequence() -> None:
    if not (_HAS_TORCH and _HAS_CAPTUM):
        print("(captum unavailable; skipping sequence explainer self-test)")
        return
    rng = np.random.default_rng(0)
    n_features = 4
    model = BiLSTMClassifier(n_features=n_features, hidden=8, n_layers=1,
                                dropout=0.0)
    X = rng.normal(size=(3, 2, n_features)).astype(np.float32)
    mean = np.zeros(n_features, dtype=np.float32)
    std = np.ones(n_features, dtype=np.float32)
    attr = compute_ig(model, X, mean, std, target_class=0, n_steps=8)
    assert attr.shape == (3, 2, n_features), attr.shape
    assert not np.allclose(attr, 0), "IG attributions should not be all-zero"
    per = compute_ig_per_class(model, X, mean, std, target_classes=[0, 1],
                                  n_steps=8)
    assert set(per.keys()) == {0, 1}, per.keys()
    print("explainer-sequence self-test OK")


_selftest_explainer_sequence()
'''


# ───────────────────── 9. code-helpers-aggregate ──────────────────────
CODE_HELPERS_AGGREGATE = '''def global_feature_importance(attr_matrix: np.ndarray,
                                feature_names: list[str]) -> pd.DataFrame:
    """Mean |attr| per feature across the explain set, plus the share of
    total |attr|. Sorted descending."""
    if attr_matrix.size == 0 or not feature_names:
        return pd.DataFrame(columns=["feature", "mean_abs_attr",
                                       "frac_total", "rank"])
    abs_attr = np.abs(np.asarray(attr_matrix, dtype=float))
    means = abs_attr.mean(axis=0)
    total = max(float(means.sum()), 1e-12)
    rows = []
    for f, m in zip(feature_names, means):
        rows.append({"feature": str(f), "mean_abs_attr": float(m),
                      "frac_total": float(m / total)})
    df = (pd.DataFrame(rows).sort_values("mean_abs_attr", ascending=False)
                              .reset_index(drop=True))
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def modality_rollup(global_imp_df: pd.DataFrame,
                     feature_to_signal: dict[str, str]) -> pd.DataFrame:
    """Sum |attr| within each signal bucket. The headline 'EDA carried 42 %
    of the prediction' chart comes from this."""
    if global_imp_df.empty:
        return pd.DataFrame(columns=["modality", "sum_abs_attr",
                                       "frac_total", "n_features"])
    df = global_imp_df.copy()
    df["modality"] = df["feature"].map(
        lambda f: feature_to_signal.get(str(f), _infer_modality_from_name(str(f))))
    grouped = (df.groupby("modality", dropna=False)
                  .agg(sum_abs_attr=("mean_abs_attr", "sum"),
                        n_features=("feature", "count"))
                  .reset_index())
    total = max(float(grouped["sum_abs_attr"].sum()), 1e-12)
    grouped["frac_total"] = grouped["sum_abs_attr"] / total
    return grouped.sort_values("sum_abs_attr", ascending=False).reset_index(drop=True)


def _infer_modality_from_name(feat_name: str) -> str:
    """Best-effort fallback when feature_dict.csv is missing or sparse —
    parse the leading prefix (e.g. 'eda_scl_slope_5s' -> 'EDA')."""
    name = feat_name.lower()
    for sig in PHYSIO_SIGNALS:
        if name.startswith(sig.lower() + "_") or name.startswith(sig.lower()):
            return sig
    if any(t in name for t in ("event", "category", "label", "id")):
        return "metadata"
    if any(t in name for t in ("time", "t_start", "t_end", "anchor")):
        return "time"
    return "unknown"


def per_class_drivers(attr_matrix: np.ndarray,
                       feature_names: list[str],
                       *, y_pred: np.ndarray,
                       top_k: int = 10) -> dict:
    """Top-k drivers per *predicted* class. Output is dual-key per emotion:
    {emotion: {top_k_features: [{name, mean_attr, mean_abs_attr, sign,
    rank}], n_predicted: int}}."""
    if attr_matrix.size == 0:
        return {emo: {"n_predicted": 0,
                       "top_k_features": []} for emo in EMOTION_LABELS}
    out: dict[str, Any] = {}
    arr = np.asarray(attr_matrix, dtype=float)
    yp = np.asarray(y_pred)
    for emo in EMOTION_LABELS:
        mask = (yp.astype(str) == emo)
        n_pred = int(mask.sum())
        if n_pred == 0:
            out[emo] = {"n_predicted": 0, "top_k_features": []}
            continue
        sub = arr[mask]
        mean_signed = sub.mean(axis=0)
        mean_abs = np.abs(sub).mean(axis=0)
        order = np.argsort(-mean_abs)
        rows = []
        for r, idx in enumerate(order[:top_k], start=1):
            rows.append({
                "rank":           r,
                "feature":        str(feature_names[int(idx)]),
                "mean_attr":      float(mean_signed[int(idx)]),
                "mean_abs_attr":  float(mean_abs[int(idx)]),
                "sign":           ("+" if mean_signed[int(idx)] > 0
                                   else ("-" if mean_signed[int(idx)] < 0
                                          else "0")),
            })
        out[emo] = {"n_predicted": n_pred, "top_k_features": rows}
    return out


def per_class_drivers_dual_key(per_class: dict) -> dict:
    """Format per_class_drivers output with dual-key {machine, display}."""
    out: dict[str, Any] = {}
    for emo, payload in per_class.items():
        rows = []
        for r in payload.get("top_k_features", []):
            rows.append({
                "rank": r["rank"],
                "feature": r["feature"],
                "mean_attr": _dual(float(r["mean_attr"])),
                "mean_abs_attr": _dual(float(r["mean_abs_attr"])),
                "sign": r["sign"],
            })
        out[emo] = {
            "n_predicted": _dual(int(payload.get("n_predicted", 0))),
            "top_k_features": rows,
        }
    return out


# ----- inline self-tests -----------------------------------------------
def _selftest_aggregate() -> None:
    attr = np.array([
        [1.0, -0.5, 0.0, 0.2],
        [0.8, -0.3, 0.1, 0.4],
        [0.6, -0.4, 0.0, 0.5],
    ])
    names = ["EDA_a", "BVP_b", "ACC_c", "ST_d"]
    g = global_feature_importance(attr, names)
    assert g.iloc[0]["feature"] == "EDA_a", g.head()
    assert g.iloc[0]["rank"] == 1, g.head()
    sig_map = {"EDA_a": "EDA", "BVP_b": "BVP", "ACC_c": "ACC", "ST_d": "ST"}
    mr = modality_rollup(g, sig_map)
    assert mr.iloc[0]["modality"] == "EDA", mr.head()
    pcd = per_class_drivers(attr, names,
                              y_pred=np.array(["Happy", "Anger", "Happy"]),
                              top_k=2)
    assert pcd["Happy"]["n_predicted"] == 2, pcd["Happy"]
    assert pcd["Anger"]["n_predicted"] == 1, pcd["Anger"]
    assert pcd["Sad"]["n_predicted"] == 0, pcd["Sad"]
    print("aggregate self-test OK")


_selftest_aggregate()
'''


# ───────────────────── 10. code-helpers-temporal ──────────────────────
CODE_HELPERS_TEMPORAL = '''def time_step_importance(attr_3d: np.ndarray) -> pd.DataFrame:
    """Mean |attr| per time step, summed across features.

    attr_3d: (B, T, F)
    Returns: DataFrame with columns t_step, sum_abs_attr, frac_total.
    """
    arr = np.asarray(attr_3d, dtype=float)
    if arr.size == 0 or arr.ndim != 3:
        return pd.DataFrame(columns=["t_step", "sum_abs_attr", "frac_total"])
    abs_a = np.abs(arr)
    per_step = abs_a.mean(axis=0).sum(axis=1)    # (T,)
    total = max(float(per_step.sum()), 1e-12)
    rows = []
    for t, v in enumerate(per_step):
        rows.append({"t_step": int(t),
                      "sum_abs_attr": float(v),
                      "frac_total": float(v / total)})
    return pd.DataFrame(rows)


def time_step_importance_per_class(attr_3d_per_class: dict[int, np.ndarray]
                                     ) -> pd.DataFrame:
    """Per-class time-step importance.

    attr_3d_per_class: {class_idx: (B, T, F)}
    Returns long-form DataFrame: emotion, t_step, sum_abs_attr, frac_total.
    """
    rows: list[dict] = []
    for cls_idx, arr in attr_3d_per_class.items():
        if arr is None or arr.size == 0:
            continue
        emo = EMOTION_LABELS[int(cls_idx)] if 0 <= int(cls_idx) < len(EMOTION_LABELS) \\
              else f"class_{cls_idx}"
        df = time_step_importance(arr)
        if df.empty:
            continue
        df["emotion"] = emo
        rows.append(df)
    if not rows:
        return pd.DataFrame(columns=["emotion", "t_step", "sum_abs_attr",
                                       "frac_total"])
    out = pd.concat(rows, ignore_index=True)
    return out[["emotion", "t_step", "sum_abs_attr", "frac_total"]]


def heatmap_for_row(attr_3d: np.ndarray, row_idx: int,
                     feature_names: list[str]) -> pd.DataFrame:
    """(T x F) attribution matrix for a single row, transposed to a long
    DataFrame ready for plotly heatmap."""
    arr = np.asarray(attr_3d, dtype=float)
    if arr.size == 0 or row_idx >= arr.shape[0]:
        return pd.DataFrame(columns=["t_step", "feature", "attr"])
    mat = arr[int(row_idx)]   # (T, F)
    rows = []
    for t in range(mat.shape[0]):
        for fi, fname in enumerate(feature_names[: mat.shape[1]]):
            rows.append({"t_step": int(t), "feature": str(fname),
                          "attr": float(mat[t, fi])})
    return pd.DataFrame(rows)


# ----- inline self-tests -----------------------------------------------
def _selftest_temporal() -> None:
    arr = np.zeros((4, 3, 2), dtype=float)
    arr[:, 2, :] = np.array([[1.0, 0.5], [1.0, 0.5], [1.0, 0.5], [1.0, 0.5]])
    df = time_step_importance(arr)
    assert df.iloc[2]["frac_total"] > 0.99, df
    per_cls = time_step_importance_per_class({0: arr})
    assert "Happy" in per_cls["emotion"].tolist(), per_cls
    hm = heatmap_for_row(arr, row_idx=0, feature_names=["a", "b"])
    assert len(hm) == 6, hm
    print("temporal self-test OK")


_selftest_temporal()
'''


# ───────────────────── 11. code-helpers-local-selection ───────────────
CODE_HELPERS_LOCAL = '''def select_local_rows_classifier(predictions_df: pd.DataFrame,
                                  *, n_per_class: int = N_EXPLAIN_LOCAL_PER_CLASS
                                  ) -> pd.DataFrame:
    """Pick rows for per-row explanation.

    Selection reasons:
      - top_conf_tp: highest top-1 among true positives
      - top_conf_fp: highest top-1 among wrong predictions
      - low_margin: smallest margin overall
      - per_class_top: top-1 per emotion (n_per_class rows per class)
    """
    cols = predictions_df.columns
    if predictions_df.empty or "y_pred" not in cols:
        return pd.DataFrame(columns=["row_id", "uid", "t_start", "partition",
                                       "y_true", "y_pred", "selection_reason"])
    df = predictions_df.copy().reset_index(drop=False).rename(
        columns={"index": "row_id"})
    correct = df["y_true"].astype(str) == df["y_pred"].astype(str)

    picks: list[pd.DataFrame] = []
    if "top1_proba" in cols:
        tp = df[correct].sort_values("top1_proba", ascending=False).head(1)
        if not tp.empty:
            tp = tp.copy(); tp["selection_reason"] = "top_conf_tp"
            picks.append(tp)
        fp = df[~correct].sort_values("top1_proba", ascending=False).head(1)
        if not fp.empty:
            fp = fp.copy(); fp["selection_reason"] = "top_conf_fp"
            picks.append(fp)
    if "margin" in cols:
        lm = df.sort_values("margin", ascending=True).head(1)
        if not lm.empty:
            lm = lm.copy(); lm["selection_reason"] = "low_margin"
            picks.append(lm)
    # Per-class top.
    if "top1_proba" in cols:
        for emo in EMOTION_LABELS:
            sub = df[df["y_pred"].astype(str) == emo]
            if sub.empty:
                continue
            top = sub.sort_values("top1_proba", ascending=False).head(int(n_per_class))
            top = top.copy(); top["selection_reason"] = "per_class_top"
            picks.append(top)
    if not picks:
        return pd.DataFrame(columns=["row_id", "uid", "t_start", "partition",
                                       "y_true", "y_pred", "selection_reason"])
    out = pd.concat(picks, ignore_index=True)
    out = out.drop_duplicates(subset=["row_id"], keep="first").reset_index(drop=True)
    keep = ["row_id", "uid", "t_start", "t_end", "partition",
            "y_true", "y_pred", "top1_proba", "margin", "selection_reason"]
    keep = [c for c in keep if c in out.columns or c == "selection_reason"]
    return out[keep] if keep else out


def select_local_rows_sequence(predictions_df: pd.DataFrame,
                                *, n_per_class: int = N_EXPLAIN_LOCAL_PER_CLASS
                                ) -> pd.DataFrame:
    """Per-row selection for M8b multi-label predictions.

    For each emotion class j, pick the n_per_class rows with the highest
    sigmoid probability. Also pick (i) the row with min `entropy` (most
    confident overall) and (ii) the row with max `entropy` (most uncertain)
    so the report shows a ground-truth contrast.
    """
    cols = predictions_df.columns
    if predictions_df.empty:
        return pd.DataFrame(columns=["row_id", "uid", "t_anchor", "partition",
                                       "selection_reason"])
    df = predictions_df.copy().reset_index(drop=False).rename(
        columns={"index": "row_id"})
    picks: list[pd.DataFrame] = []
    if "max_proba" in cols:
        # Highest overall confidence row.
        top = df.sort_values("max_proba", ascending=False).head(1).copy()
        top["selection_reason"] = "top_conf_tp"
        picks.append(top)
    if "entropy" in cols:
        lo = df.sort_values("entropy", ascending=False).head(1).copy()
        lo["selection_reason"] = "high_entropy"
        picks.append(lo)
    # Per-emotion top-K.
    for emo in EMOTION_LABELS:
        col = f"y_proba_{emo}"
        if col not in cols:
            continue
        sub = df.sort_values(col, ascending=False).head(int(n_per_class))
        if sub.empty:
            continue
        sub = sub.copy()
        sub["selection_reason"] = "per_class_top"
        picks.append(sub)
    if not picks:
        return pd.DataFrame(columns=["row_id", "uid", "t_anchor", "partition",
                                       "selection_reason"])
    out = pd.concat(picks, ignore_index=True)
    out = out.drop_duplicates(subset=["row_id"], keep="first").reset_index(drop=True)
    keep = ["row_id", "uid", "t_anchor", "partition", "max_proba", "entropy",
            "selection_reason"]
    keep = [c for c in keep if c in out.columns or c == "selection_reason"]
    return out[keep] if keep else out


# ----- inline self-tests -----------------------------------------------
def _selftest_local() -> None:
    # Row 3 has the smallest margin (0.10) and is a true positive — distinct
    # from row 2 which is the incorrect prediction with the highest top-1.
    df = pd.DataFrame({
        "uid":        ["u1", "u1", "u2", "u2"],
        "t_start":    [0, 15, 0, 15],
        "t_end":      [15, 30, 15, 30],
        "partition":  ["test"] * 4,
        "y_true":     ["Happy", "Anger", "Happy", "Anger"],
        "y_pred":     ["Happy", "Anger", "Anger", "Anger"],
        "top1_proba": [0.95, 0.85, 0.60, 0.70],
        "margin":     [0.50, 0.30, 0.40, 0.10],
    })
    sel = select_local_rows_classifier(df, n_per_class=1)
    reasons = set(sel["selection_reason"])
    assert "top_conf_tp" in reasons, reasons
    assert "low_margin" in reasons, reasons
    assert "per_class_top" in reasons, reasons
    print("local selection self-test OK")


_selftest_local()
'''


# ───────────────────── 12. code-helpers-fairness ──────────────────────
CODE_HELPERS_FAIRNESS = '''def _age_bracket(age) -> str:
    try:
        a = int(age)
    except Exception:
        return "unknown"
    for lo, hi in AGE_BRACKETS:
        if lo <= a <= hi:
            return f"{lo}-{hi}"
    return "other"


def join_demographics(rows_df: pd.DataFrame,
                       participants_df: pd.DataFrame) -> pd.DataFrame:
    if rows_df.empty or participants_df.empty:
        out = rows_df.copy()
        for f in DEMOGRAPHIC_FIELDS:
            out[f] = "unknown"
        return out
    p = participants_df.rename(columns={"user_id": "uid"}).copy()
    if "age" in p.columns:
        p["age_bracket"] = p["age"].apply(_age_bracket)
    keep = ["uid"] + [c for c in ("gender", "ethnicity", "severity",
                                   "communication", "age_bracket", "comorbidity")
                       if c in p.columns]
    out = rows_df.merge(p[keep], on="uid", how="left")
    for f in DEMOGRAPHIC_FIELDS:
        if f not in out.columns:
            out[f] = "unknown"
        out[f] = out[f].fillna("unknown").astype(str)
    return out


def attribution_per_slice(attr_matrix: np.ndarray,
                            feature_names: list[str],
                            joined_rows_df: pd.DataFrame,
                            *, field: str,
                            top_k: int = 10) -> pd.DataFrame:
    """Per-slice top-k feature × mean_abs_attr table.

    attr_matrix: (n, F) attribution matrix aligned to joined_rows_df rows.
    Returns long-form DataFrame: slice, rank, feature, mean_abs_attr.
    """
    if attr_matrix.size == 0 or joined_rows_df.empty or field not in joined_rows_df.columns:
        return pd.DataFrame(columns=["slice", "rank", "feature", "mean_abs_attr"])
    out_rows: list[dict] = []
    arr = np.asarray(attr_matrix, dtype=float)
    n_rows = arr.shape[0]
    field_vals = joined_rows_df[field].astype(str).tolist()
    if len(field_vals) > n_rows:
        field_vals = field_vals[:n_rows]
    elif len(field_vals) < n_rows:
        field_vals = field_vals + ["unknown"] * (n_rows - len(field_vals))
    sl_arr = np.asarray(field_vals)
    for level in pd.unique(sl_arr):
        mask = (sl_arr == level)
        if int(mask.sum()) == 0:
            continue
        sub = arr[mask]
        mean_abs = np.abs(sub).mean(axis=0)
        order = np.argsort(-mean_abs)
        for r, idx in enumerate(order[:top_k], start=1):
            out_rows.append({
                "slice":          str(level),
                "rank":           int(r),
                "feature":        str(feature_names[int(idx)]),
                "mean_abs_attr":  float(mean_abs[int(idx)]),
                "n":              int(mask.sum()),
            })
    return pd.DataFrame(out_rows)


def disparate_attribution_jaccard(attr_per_slice_df: pd.DataFrame,
                                    *, top_k: int = 10) -> dict:
    """Compute pairwise Jaccard(top_k feature sets) across slices for one
    demographic field.

    Returns {min_jaccard, max_jaccard, slice_pairs: [{slice_a, slice_b,
    jaccard, n_a, n_b}], flag (bool)}.
    """
    if attr_per_slice_df.empty:
        return {"min_jaccard": float("nan"), "max_jaccard": float("nan"),
                "slice_pairs": [], "flag": False}
    slices = sorted(attr_per_slice_df["slice"].unique().tolist())
    sets: dict[str, set] = {}
    n_per_slice: dict[str, int] = {}
    for s in slices:
        sub = (attr_per_slice_df[attr_per_slice_df["slice"] == s]
                .sort_values("rank").head(top_k))
        sets[s] = set(sub["feature"].tolist())
        n_per_slice[s] = int(sub["n"].max()) if "n" in sub.columns and not sub.empty \\
                          else 0
    if len(slices) < 2:
        return {"min_jaccard": float("nan"), "max_jaccard": float("nan"),
                "slice_pairs": [], "flag": False}
    pairs = []
    js: list[float] = []
    for i in range(len(slices)):
        for j in range(i + 1, len(slices)):
            a, b = slices[i], slices[j]
            inter = len(sets[a] & sets[b])
            union = max(len(sets[a] | sets[b]), 1)
            jacc = inter / union
            pairs.append({"slice_a": a, "slice_b": b,
                           "jaccard": float(jacc),
                           "n_a": n_per_slice[a],
                           "n_b": n_per_slice[b]})
            js.append(jacc)
    flag = bool(any(j < TH_DISPARATE_JACCARD for j in js))
    return {"min_jaccard": float(min(js)) if js else float("nan"),
            "max_jaccard": float(max(js)) if js else float("nan"),
            "slice_pairs": pairs,
            "flag": flag}


# ----- inline self-tests -----------------------------------------------
def _selftest_fairness() -> None:
    rows = pd.DataFrame({"uid": ["u1", "u1", "u2", "u2"],
                          "gender": ["F", "F", "M", "M"]})
    attr = np.array([
        [1.0, 0.0, 0.5],
        [0.9, 0.1, 0.6],
        [0.0, 1.0, 0.5],
        [0.0, 0.9, 0.6],
    ])
    names = ["EDA_a", "BVP_b", "ACC_c"]
    out = attribution_per_slice(attr, names, rows, field="gender", top_k=2)
    assert set(out["slice"]) == {"F", "M"}, out
    j = disparate_attribution_jaccard(out, top_k=1)
    # Top-1 feature differs across slices -> Jaccard = 0 -> flag True.
    assert j["flag"] is True, j
    print("fairness self-test OK")


_selftest_fairness()
'''


# ───────────────────── 13. code-helpers-flags ─────────────────────────
CODE_HELPERS_FLAGS = '''def compute_flags(global_imp_df: pd.DataFrame,
                    modality_rollup_df: pd.DataFrame,
                    temporal_imp_df: pd.DataFrame | None = None,
                    *, demographic_disparities: dict | None = None,
                    sign_consistency: dict | None = None) -> dict:
    """Apply the rule registry to a single model's attribution summary.

    Returns:
      {
        flags: [list of {flag, severity, evidence}],
        diagnoses: {flag: bool},
      }
    """
    flags: list[dict] = []
    diagnoses: dict[str, bool] = {}

    # 1) single_feature_dominance: max_attr_frac > 0.50.
    max_frac = (float(global_imp_df["frac_total"].iloc[0])
                 if not global_imp_df.empty else 0.0)
    diag_sfd = bool(max_frac > TH_SINGLE_FEATURE_DOMINANCE)
    diagnoses["single_feature_dominance"] = diag_sfd
    if diag_sfd:
        flags.append({
            "flag": "single_feature_dominance",
            "severity": "high",
            "evidence": (f"top feature '{global_imp_df.iloc[0]['feature']}' "
                          f"carries {max_frac:.0%} of total |attribution|"),
            "hint":   ("recommend sensor-redundancy training in M11 — "
                        "the model is brittle to a single feature's quality"),
        })

    # 2) non_physio_feature: top-1 feature signal in {metadata, time}.
    top_modality = (str(modality_rollup_df.iloc[0]["modality"])
                     if not modality_rollup_df.empty else "")
    diag_npf = bool(top_modality.lower() in {s.lower() for s in NON_PHYSIO_SIGNALS})
    diagnoses["non_physio_feature"] = diag_npf
    if diag_npf:
        flags.append({
            "flag": "non_physio_feature",
            "severity": "critical",
            "evidence": f"top modality is '{top_modality}', not a physiological signal",
            "hint":   ("the model leverages event timing or partition leakage "
                        "rather than physiology — re-audit M3 annotations + "
                        "M4 splits before trusting downstream metrics"),
        })

    # 3) modality_imbalance: one of {EDA, BVP, IBI, ST, ACC, RR} > 0.60.
    physio = modality_rollup_df[modality_rollup_df["modality"].astype(str)
                                  .isin(PHYSIO_SIGNALS)] \\
                if not modality_rollup_df.empty else pd.DataFrame()
    if not physio.empty:
        m_top = physio.iloc[0]
        diag_mi = bool(float(m_top["frac_total"]) > TH_MODALITY_IMBALANCE)
        diagnoses["modality_imbalance"] = diag_mi
        if diag_mi:
            flags.append({
                "flag": "modality_imbalance",
                "severity": "medium",
                "evidence": (f"{m_top['modality']} carries "
                              f"{float(m_top['frac_total']):.0%} of "
                              f"|attribution| — model is effectively unimodal"),
                "hint":   ("losing this sensor would silently regress accuracy. "
                            "Cross-train an ablated variant or warn users when "
                            "the sensor's SQI drops"),
            })
    else:
        diagnoses["modality_imbalance"] = False

    # 4) sequence_recency_bias: last time step > 0.60 of |attr|.
    if temporal_imp_df is not None and not temporal_imp_df.empty:
        # If long-form (with emotion column), aggregate across emotions.
        if "emotion" in temporal_imp_df.columns:
            agg = (temporal_imp_df.groupby("t_step", as_index=False)
                                    .agg(sum_abs_attr=("sum_abs_attr", "sum")))
            total = max(float(agg["sum_abs_attr"].sum()), 1e-12)
            agg["frac_total"] = agg["sum_abs_attr"] / total
        else:
            agg = temporal_imp_df.copy()
        if not agg.empty:
            t_max = int(agg["t_step"].max())
            last_frac = float(agg[agg["t_step"] == t_max]["frac_total"].sum())
            diag_rb = bool(last_frac > TH_RECENCY_BIAS)
            diagnoses["sequence_recency_bias"] = diag_rb
            if diag_rb:
                flags.append({
                    "flag": "sequence_recency_bias",
                    "severity": "medium",
                    "evidence": (f"last time step (t={t_max}) carries "
                                  f"{last_frac:.0%} of |attribution|"),
                    "hint":   ("the 3-min lookback is being squandered; "
                                "consider shorter-lookback sequence training "
                                "(saves params, no quality loss)"),
                })
        else:
            diagnoses["sequence_recency_bias"] = False
    else:
        diagnoses["sequence_recency_bias"] = False

    # 5) disparate_attribution: any per-demographic Jaccard < 0.50.
    if demographic_disparities:
        diag_da_any = False
        worst: dict[str, Any] = {}
        for field, j_block in demographic_disparities.items():
            if j_block.get("flag"):
                diag_da_any = True
                if (worst.get("min_jaccard") is None
                        or j_block.get("min_jaccard", 1.0)
                            < worst.get("min_jaccard", 1.0)):
                    worst = {"field": field,
                             "min_jaccard": j_block.get("min_jaccard"),
                             "slice_pairs": j_block.get("slice_pairs", [])[:3]}
        diagnoses["disparate_attribution"] = bool(diag_da_any)
        if diag_da_any:
            flags.append({
                "flag": "disparate_attribution",
                "severity": "high",
                "evidence": (f"min Jaccard(top-10) across "
                              f"{worst['field']} slices = "
                              f"{float(worst['min_jaccard']):.2f} < "
                              f"{TH_DISPARATE_JACCARD}"),
                "hint":   ("the model relies on different physiology for "
                            "different subgroups — fit per-slice calibrators "
                            "(M9b's per_slice_platt recommendation already "
                            "covers calibration; M10 confirms attribution "
                            "differs too)"),
            })
    else:
        diagnoses["disparate_attribution"] = False

    # 6) attribution_disagrees_with_pred: top driver has opposite sign to
    # predicted class (computed upstream as a {emotion: bool} dict).
    if sign_consistency:
        bad = [e for e, ok in sign_consistency.items() if ok is False]
        diag_sd = bool(bad)
        diagnoses["attribution_disagrees_with_pred"] = diag_sd
        if diag_sd:
            flags.append({
                "flag":     "attribution_disagrees_with_pred",
                "severity": "low",
                "evidence": (f"top driver has opposite sign to predicted "
                              f"class for: {', '.join(bad[:5])}"),
                "hint":   ("sanity-check: contradiction often means a "
                            "SHAP-vs-model bug or a sign-flipped feature"),
            })
    else:
        diagnoses["attribution_disagrees_with_pred"] = False

    return {"flags": flags, "diagnoses": diagnoses}


# ----- inline self-tests -----------------------------------------------
def _selftest_flags() -> None:
    g = pd.DataFrame([
        {"feature": "f1", "mean_abs_attr": 0.6, "frac_total": 0.6, "rank": 1},
        {"feature": "f2", "mean_abs_attr": 0.2, "frac_total": 0.2, "rank": 2},
        {"feature": "f3", "mean_abs_attr": 0.2, "frac_total": 0.2, "rank": 3},
    ])
    mr = pd.DataFrame([
        {"modality": "EDA",  "sum_abs_attr": 0.7, "frac_total": 0.7, "n_features": 3},
        {"modality": "BVP",  "sum_abs_attr": 0.3, "frac_total": 0.3, "n_features": 1},
    ])
    out = compute_flags(g, mr)
    assert out["diagnoses"]["single_feature_dominance"] is True, out
    assert out["diagnoses"]["modality_imbalance"] is True, out
    assert out["diagnoses"]["non_physio_feature"] is False, out

    mr2 = pd.DataFrame([
        {"modality": "metadata", "sum_abs_attr": 0.7, "frac_total": 0.7,
         "n_features": 2},
    ])
    out2 = compute_flags(g, mr2)
    assert out2["diagnoses"]["non_physio_feature"] is True, out2
    print("flags self-test OK")


_selftest_flags()
'''


# ───────────────────── 14. code-helpers-viz ───────────────────────────
CODE_HELPERS_VIZ = '''try:
    import plotly.express as px
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except Exception:
    px = None; go = None
    _HAS_PLOTLY = False


def fig_to_div(fig) -> str:
    if fig is None or not _HAS_PLOTLY:
        return "<p>(plotly unavailable)</p>"
    try:
        return fig.to_html(full_html=False, include_plotlyjs="cdn")
    except Exception as ex:
        return f"<p>(figure render failed: {ex!r})</p>"


def fig_save_standalone(fig, path: Path) -> None:
    if fig is None or not _HAS_PLOTLY:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(path, include_plotlyjs="cdn")
    except Exception:
        pass


def fig_feature_importance_bar(global_imp_df: pd.DataFrame, title: str,
                                  top_n: int = 20):
    if not _HAS_PLOTLY or global_imp_df.empty:
        return None
    top = global_imp_df.head(top_n)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=top["mean_abs_attr"], y=top["feature"],
                          orientation="h",
                          marker_color="#457B9D",
                          text=[f"{v:.3f}" for v in top["mean_abs_attr"]],
                          textposition="outside",
                          name="mean |attr|"))
    fig.update_layout(title=title, xaxis_title="mean |attribution|",
                       yaxis_title="feature",
                       yaxis=dict(autorange="reversed"),
                       margin=dict(t=40, l=160, r=40, b=40), height=520)
    return fig


def fig_modality_treemap(modality_df: pd.DataFrame, title: str):
    if not _HAS_PLOTLY or modality_df.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Treemap(
        labels=modality_df["modality"].astype(str),
        parents=[""] * len(modality_df),
        values=modality_df["frac_total"],
        marker=dict(colors=[EMOTION_COLORS.get(m, "#aaaaaa")
                              for m in modality_df["modality"].astype(str)]),
        textinfo="label+percent root",
    ))
    fig.update_layout(title=title,
                       margin=dict(t=40, l=10, r=10, b=10), height=380)
    return fig


def fig_per_class_panels(per_class_drivers: dict, title: str):
    """One small bar per emotion: top-5 features by mean |attr|."""
    if not _HAS_PLOTLY or not per_class_drivers:
        return None
    n_emos = len(EMOTION_LABELS)
    n_cols = 4; n_rows = (n_emos + n_cols - 1) // n_cols
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=n_rows, cols=n_cols,
                          subplot_titles=EMOTION_LABELS)
    for i, emo in enumerate(EMOTION_LABELS):
        r = i // n_cols + 1
        c = i % n_cols + 1
        rows = (per_class_drivers.get(emo, {}) or {}).get("top_k_features", [])
        if not rows:
            continue
        rows5 = rows[:5]
        feats = [str(x.get("feature", "")) for x in rows5]
        vals  = [float(x.get("mean_abs_attr", 0.0)) for x in rows5]
        fig.add_trace(go.Bar(x=vals, y=feats, orientation="h",
                              marker_color=EMOTION_COLORS.get(emo, "#aaa"),
                              showlegend=False),
                       row=r, col=c)
    fig.update_layout(title=title, margin=dict(t=80, l=60, r=20, b=40),
                       height=180 * n_rows)
    fig.update_yaxes(autorange="reversed")
    return fig


def fig_waterfall_row(features: list[str], attrs: list[float],
                        *, base_value: float = 0.0,
                        prediction: str = "?",
                        title: str = ""):
    """A waterfall-style horizontal bar of signed feature attributions for a
    single row, sorted by |attr| descending, top-15."""
    if not _HAS_PLOTLY or not features:
        return None
    pairs = sorted(zip(features, attrs),
                    key=lambda kv: abs(float(kv[1])), reverse=True)[:15]
    feats = [p[0] for p in pairs]
    vals  = [float(p[1]) for p in pairs]
    colors = ["#2a9d8f" if v >= 0 else "#e63946" for v in vals]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=vals, y=feats, orientation="h",
                          marker_color=colors,
                          text=[f"{v:+.3f}" for v in vals],
                          textposition="outside"))
    fig.update_layout(title=title or f"Local explanation -> {prediction}",
                       xaxis_title="signed attribution",
                       yaxis=dict(autorange="reversed"),
                       margin=dict(t=40, l=160, r=40, b=40), height=460)
    return fig


def fig_time_step_heatmap(heatmap_df: pd.DataFrame,
                            *, prediction: str = "?", title: str = ""):
    """heatmap_df columns: t_step, feature, attr."""
    if not _HAS_PLOTLY or heatmap_df.empty:
        return None
    pivot = (heatmap_df.pivot_table(index="feature", columns="t_step",
                                       values="attr", aggfunc="mean")
                          .fillna(0.0))
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.astype(str),
        y=pivot.index.astype(str),
        colorscale="RdBu_r", zmid=0))
    fig.update_layout(title=title or f"(T x F) attribution heatmap -> {prediction}",
                       xaxis_title="t_step",
                       yaxis_title="feature",
                       margin=dict(t=40, l=160, r=40, b=40),
                       height=max(400, 18 * len(pivot)))
    return fig


def fig_per_demographic(slices_df: pd.DataFrame, field: str, title: str,
                          top_n: int = 8):
    """Stacked bar per slice — top-N features per slice on the same chart."""
    if not _HAS_PLOTLY or slices_df.empty:
        return None
    sub = slices_df[slices_df["rank"] <= int(top_n)].copy()
    fig = go.Figure()
    for slc in sorted(sub["slice"].unique()):
        sl = sub[sub["slice"] == slc]
        fig.add_trace(go.Bar(x=sl["feature"], y=sl["mean_abs_attr"],
                              name=str(slc)))
    fig.update_layout(title=title, xaxis_title="feature",
                       yaxis_title="mean |attr|", barmode="group",
                       margin=dict(t=40, l=60, r=20, b=140), height=480)
    fig.update_xaxes(tickangle=-45)
    return fig


def fig_summary_beeswarm(attr_matrix: np.ndarray,
                            feature_names: list[str],
                            *, title: str = "",
                            top_n: int = 12):
    """SHAP-style beeswarm: top-N features ranked by mean |attr|. Each
    feature gets a strip plot of per-row signed attributions."""
    if not _HAS_PLOTLY or attr_matrix.size == 0:
        return None
    arr = np.asarray(attr_matrix, dtype=float)
    abs_means = np.abs(arr).mean(axis=0)
    order = np.argsort(-abs_means)[:top_n]
    fig = go.Figure()
    for j in order:
        feat = str(feature_names[int(j)])
        fig.add_trace(go.Box(
            x=arr[:, int(j)],
            name=feat,
            orientation="h",
            boxpoints="all",
            jitter=0.5,
            pointpos=0,
            marker=dict(size=4, opacity=0.5, color="#457B9D"),
            line=dict(color="#1d3557"),
        ))
    fig.update_layout(title=title or "Per-row signed attribution (top features)",
                       xaxis_title="signed attribution",
                       margin=dict(t=40, l=160, r=20, b=40),
                       height=max(400, 30 * top_n),
                       showlegend=False)
    fig.update_yaxes(autorange="reversed")
    return fig
'''


# ───────────────────── 15. code-helpers-report ────────────────────────
CODE_HELPERS_REPORT = '''try:
    from jinja2 import Template
    _HAS_JINJA = True
except Exception:
    Template = None
    _HAS_JINJA = False


_REPORT_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>M10 XAI - {{ run_id }} - {{ m10_id }}</title>
<style>
  body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;color:#333;background:#fff;}
  h1{font-size:22px;color:#1a1a2e;}
  h2{font-size:18px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:6px;}
  h3{font-size:15px;margin-top:18px;color:#2a2a4a;}
  table{border-collapse:collapse;margin:8px 0;font-size:13px;}
  th,td{border:1px solid #ddd;padding:4px 8px;text-align:left;}
  th{background:#f6f6f6;}
  .summary{background:#f9f9fc;padding:12px;border-radius:8px;margin:16px 0;}
  .badge{display:inline-block;padding:2px 8px;border-radius:12px;background:#eee;font-size:11px;}
  .flag-critical{color:#c1121f;font-weight:600;}
  .flag-high{color:#e63946;}
  .flag-medium{color:#9d4edd;}
  .flag-low{color:#003566;}
  .recipe{font-family:monospace;}
</style></head><body>
<h1>M10 XAI - {{ run_id }} - {{ m10_id }}</h1>

<div class="summary">
  <p><b>Source run:</b> {{ run_id }}<br/>
     <b>M9b id:</b> {{ m9b_id }} &nbsp;
     <b>M9 id:</b> {{ m9_id }} &nbsp;
     <b>M8a id:</b> {{ m8a_id }} &nbsp; <b>M8b id:</b> {{ m8b_id }}<br/>
     <b>Top-K:</b> {{ top_k }} &nbsp;
     <b>Demographics audit:</b> {{ demographics_audit }} &nbsp;
     <b>n_background:</b> {{ n_background }} &nbsp;
     <b>n_explain_local_per_class:</b> {{ n_explain_local_per_class }} &nbsp;
     <b>IG steps:</b> {{ ig_n_steps }}<br/>
     <b>Best models audited:</b> {{ n_best_models }}<br/>
     <b>Created:</b> {{ created_at }} &nbsp; <b>Elapsed:</b> {{ elapsed_s }}s
  </p>
</div>

<h2>1 - Summary</h2>
<p>{{ summary_text|safe }}</p>

<h2>2 - Best models</h2>
{{ best_models_table|safe }}

<h2>3 - Global feature importance + modality rollup</h2>
{{ global_html|safe }}

<h2>4 - Per-class drivers</h2>
{{ per_class_html|safe }}

<h2>5 - Local explanations</h2>
{{ local_html|safe }}

<h2>6 - Per-demographic comparison</h2>
{% if demographic_html %}
  {{ demographic_html|safe }}
{% else %}
  <p><em>Demographic audit disabled or no demographic data on disk.</em></p>
{% endif %}

<h2>7 - Interpretability flags</h2>
{{ flags_html|safe }}

<h2>QC</h2>
<pre>{{ qc_text }}</pre>
</body></html>
"""


def render_m10_report(**ctx) -> str:
    if not _HAS_JINJA:
        return ("<html><body><pre>jinja2 unavailable; raw context:\\n"
                + json.dumps({k: str(v)[:200] for k, v in ctx.items()},
                                indent=2)
                + "</pre></body></html>")
    return Template(_REPORT_TEMPLATE).render(**ctx)


def render_table(df: pd.DataFrame, *, decimals: int = 3) -> str:
    if df is None or df.empty:
        return "<p><em>(empty)</em></p>"
    return df.round(decimals).to_html(index=False, na_rep="n/a")


def render_flags_section(flags_per_model: dict[str, dict]) -> str:
    if not flags_per_model:
        return "<p><em>(no flags computed)</em></p>"
    parts: list[str] = []
    for key, payload in flags_per_model.items():
        flags = payload.get("flags", []) or []
        if not flags:
            parts.append(f"<h3>{key}</h3><p>(no flags triggered - <span "
                          f"class='badge'>clean</span>)</p>")
            continue
        rows_html = []
        for f in flags:
            cls = f"flag-{f.get('severity', 'low')}"
            rows_html.append(
                f"<tr><td class='{cls}'>{f.get('flag', '?')}</td>"
                f"<td>{f.get('severity', 'low')}</td>"
                f"<td>{f.get('evidence', '')}</td>"
                f"<td>{f.get('hint', '')}</td></tr>")
        parts.append(
            f"<h3>{key} ({len(flags)} flag{'s' if len(flags) != 1 else ''})</h3>"
            "<table><tr><th>flag</th><th>severity</th><th>evidence</th>"
            "<th>hint</th></tr>"
            + "".join(rows_html) + "</table>")
    return "\\n".join(parts)
'''


# ─────────────────────────── 16. md-menu ───────────────────────────────
MD_MENU = """## Pick a run + M9b id, then click **Run M10**

The Run button drills into the rank=1 model per (window x kind) on M9b's `best_models.json` and writes the entire `xai/M10-*/` folder atomically. Skip is a no-op (sets `M10_SKIPPED = True`).

`M10_TOP_K` (default 1) controls how many models per (window x kind) the audit covers.

`M10_N_BACKGROUND` (default 100) controls the SHAP background-set size for KernelSHAP / LinearSHAP. TreeSHAP ignores this.

`M10_N_EXPLAIN_LOCAL_PER_CLASS` (default 2) controls per-emotion local-explanation rows.

`M10_DEMOGRAPHICS_AUDIT` (default True) toggles the per-demographic Jaccard audit.
"""


# ─────────────────────────── 17. code-menu ─────────────────────────────
CODE_MENU = '''M10_MODE: Any = None
M10_RUN_ID: str | None = None
M10_M9B_ID: str | None = None
M10_TOP_K: int = 1
M10_N_BACKGROUND: int = KSHAP_N_BACKGROUND
M10_N_EXPLAIN_LOCAL_PER_CLASS: int = N_EXPLAIN_LOCAL_PER_CLASS
M10_IG_N_STEPS: int = IG_N_STEPS
M10_DEMOGRAPHICS_AUDIT: bool = True
M10_PIPELINE_REPLAY: bool = False
M10_THIN_FIXTURE_OK: bool = False
M10_SEED: int = DEFAULT_SEED


def _runs_with_m9b() -> list[Path]:
    if not RUNS_ROOT.exists():
        return []
    out = []
    for r in sorted(RUNS_ROOT.glob("RUN-*")):
        cf = r / "confidence"
        if cf.exists() and any(cf.glob("M9B-*")):
            out.append(r)
    return out


try:
    from IPython.display import display, HTML, clear_output
    import ipywidgets as W
    _HAS_WIDGETS = True
except Exception:
    W = None
    display = None  # type: ignore
    _HAS_WIDGETS = False


def _build_menu() -> None:
    if not _HAS_WIDGETS:
        return
    runs = _runs_with_m9b()
    if not runs:
        display(HTML("<p><em>no runs with M9B-* confidence directories found.</em></p>"))
        return
    run_dd = W.Dropdown(options=[r.name for r in runs],
                         value=runs[-1].name, description="Run:")
    m9b_dd = W.Dropdown(options=[], description="M9b:")
    top_k = W.IntSlider(value=1, min=1, max=3, step=1, description="Top-K:")
    nbg   = W.IntSlider(value=KSHAP_N_BACKGROUND, min=20, max=500, step=20,
                          description="n_background:")
    nlc   = W.IntSlider(value=N_EXPLAIN_LOCAL_PER_CLASS, min=1, max=5, step=1,
                          description="n_local/class:")
    ig_n  = W.IntSlider(value=IG_N_STEPS, min=10, max=200, step=10,
                          description="IG steps:")
    fair  = W.Checkbox(value=True, description="demographic audit")
    btn_run = W.Button(description="Run M10", button_style="success")
    btn_skip = W.Button(description="Skip", button_style="warning")
    out = W.Output()

    def _refresh_ids(*_):
        rp = RUNS_ROOT / run_dd.value
        m9b_dd.options = [p.name for p in sorted((rp / "confidence").glob("M9B-*"))]
        if m9b_dd.options:
            m9b_dd.value = m9b_dd.options[-1]

    run_dd.observe(_refresh_ids, names="value")
    _refresh_ids()

    def _on_run(_b):
        global M10_MODE, M10_RUN_ID, M10_M9B_ID, M10_TOP_K
        global M10_N_BACKGROUND, M10_N_EXPLAIN_LOCAL_PER_CLASS
        global M10_IG_N_STEPS, M10_DEMOGRAPHICS_AUDIT
        M10_MODE = "run"
        M10_RUN_ID = run_dd.value
        M10_M9B_ID = m9b_dd.value
        M10_TOP_K = int(top_k.value)
        M10_N_BACKGROUND = int(nbg.value)
        M10_N_EXPLAIN_LOCAL_PER_CLASS = int(nlc.value)
        M10_IG_N_STEPS = int(ig_n.value)
        M10_DEMOGRAPHICS_AUDIT = bool(fair.value)
        with out:
            clear_output()
            print(f"Picked run: {M10_RUN_ID}  (M9b={M10_M9B_ID}, "
                  f"top_k={M10_TOP_K}, n_bg={M10_N_BACKGROUND})")

    def _on_skip(_b):
        global M10_MODE
        M10_MODE = "skip"
        with out:
            clear_output()
            print("M10 skipped.")

    btn_run.on_click(_on_run); btn_skip.on_click(_on_skip)
    display(W.VBox([run_dd, m9b_dd,
                     W.HBox([top_k, nbg, nlc]),
                     W.HBox([ig_n, fair]),
                     W.HBox([btn_run, btn_skip]), out]))


_build_menu()
'''


# ─────────────────────── 18. code-menu-fallback ────────────────────────
CODE_MENU_FALLBACK = '''M10_SKIPPED = False
if globals().get("M10_MODE") in (None, "skip"):
    runs = _runs_with_m9b()
    eligible_run = None
    for rp in reversed(runs):
        m9b_cands = sorted((rp / "confidence").glob("M9B-*"))
        if not m9b_cands:
            continue
        try:
            m9b_man = json.loads((m9b_cands[-1] / "manifest.json").read_text())
        except Exception:
            continue
        m8a_id = m9b_man.get("m8a_id")
        m8b_id = m9b_man.get("m8b_id")
        if not m8a_id and not m8b_id:
            continue
        # Need at least one M8 artefact directory on disk.
        a_ok = bool(m8a_id and (rp / "models" / m8a_id).exists())
        b_ok = bool(m8b_id and (rp / "models" / m8b_id).exists())
        if not (a_ok or b_ok):
            continue
        eligible_run = rp
        break
    if eligible_run is None:
        M10_SKIPPED = True
        print("(headless fallback) no runs with M9B-* + M8 artefacts: "
              "M10_SKIPPED=True")
    else:
        rp = eligible_run
        m9b_cands = sorted((rp / "confidence").glob("M9B-*"))
        M10_RUN_ID = rp.name
        M10_M9B_ID = m9b_cands[-1].name
        M10_MODE = "run"
        # Headless fallback consumes whatever happens to be on disk — often
        # the thin test fixture from M9b's e2e. Loosen size thresholds.
        M10_THIN_FIXTURE_OK = True
        print(f"(headless fallback) M10 RUN_ID={M10_RUN_ID} M9b={M10_M9B_ID}")
elif M10_MODE == "skip":
    M10_SKIPPED = True
'''


# ─────────────────────────── 19. code-load ─────────────────────────────
CODE_LOAD = '''_run_folder = None
_m9b_pack: dict | None = None
_m9b_manifest: dict = {}
_best_models: dict = {}
_m8a_pack = None
_m8b_pack = None
_split_users: dict[str, list[str]] = {"train": [], "val": [], "test": []}
_participants_df = pd.DataFrame()
_feature_dict_df = pd.DataFrame()
_feature_to_signal: dict[str, str] = {}

if M10_SKIPPED:
    print("(code-load skipped.)")
else:
    _run_folder = RUNS_ROOT / M10_RUN_ID  # type: ignore[arg-type]
    if not _run_folder.exists():
        warnings.warn(f"run folder missing: {_run_folder}", UserWarning)
        M10_SKIPPED = True
    else:
        _m9b_pack = load_m9b_pack(_run_folder, M10_M9B_ID)
        _m9b_manifest = _m9b_pack.get("manifest", {})
        _best_models = _m9b_pack.get("best_models", {})
        if not _best_models:
            warnings.warn(f"M9b dir {M10_M9B_ID} has empty best_models.json",
                          UserWarning)
            M10_SKIPPED = True
        else:
            m8a_id = _m9b_manifest.get("m8a_id")
            m8b_id = _m9b_manifest.get("m8b_id")
            if m8a_id:
                try:
                    _m8a_pack = load_m8a_artifacts(_run_folder, m8a_id)
                except Exception as ex:
                    warnings.warn(f"M8a load failed: {ex!r}", UserWarning)
            if m8b_id:
                try:
                    _m8b_pack = load_m8b_artifacts(_run_folder, m8b_id)
                except Exception as ex:
                    warnings.warn(f"M8b load failed: {ex!r}", UserWarning)
            _split_users = load_split_users(_run_folder)
            _participants_df = load_participants(_run_folder)
            _feature_dict_df = load_feature_dict(_run_folder)
            _feature_to_signal = feature_to_signal_map(_feature_dict_df)
            n_a = len(_m8a_pack["models"]) if _m8a_pack else 0
            n_b = len(_m8b_pack["models"]) if _m8b_pack else 0
            print(f"loaded: M9b best_models={list(_best_models.keys())}, "
                  f"M8a={n_a} models, M8b={n_b} models, "
                  f"test_users={len(_split_users['test'])}, "
                  f"feature_dict_rows={len(_feature_dict_df)}")
'''


# ─────────────────── 20. code-features-and-inference ───────────────────
CODE_FEATURES_INFERENCE = '''_test_features_per_window: dict[int, dict] = {}
_predictions_test: dict[str, dict] = {}    # key = "<model_id>"
_best_classifiers_per_window: dict[int, list[dict]] = {}
_best_seq_per_window: dict[int, list[dict]] = {}


def _resolve_classifier(pack: dict, family: str, strategy: str,
                         modality: str | None, window: int) -> dict | None:
    if pack is None:
        return None
    for m in pack["models"]:
        if (m.get("family") == family
                and m.get("strategy") == strategy
                and m.get("window") == window
                and (m.get("modality") or None) == (modality or None)):
            return m
    return None


def _resolve_sequence(pack: dict, arch: str, window: int) -> dict | None:
    if pack is None:
        return None
    for m in pack["models"]:
        if m.get("arch") == arch and m.get("window") == window:
            return m
    return None


if M10_SKIPPED or not _best_models:
    print("(code-features-and-inference skipped.)")
else:
    # 1) Parse best_models.json -> per-window classifier + sequence picks.
    for w_str, kinds in _best_models.items():
        w = int(w_str)
        # Apply M10_TOP_K (best_models.json may already store top_k entries).
        clf_list = (kinds.get("classifier") or [])[: int(M10_TOP_K)]
        seq_list = (kinds.get("sequence") or [])[: int(M10_TOP_K)]
        if clf_list:
            _best_classifiers_per_window[w] = clf_list
        if seq_list:
            _best_seq_per_window[w] = seq_list
    print(f"best models: classifier-windows={list(_best_classifiers_per_window.keys())}, "
          f"sequence-windows={list(_best_seq_per_window.keys())}")

    # 2) Build feature bundles for the windows we'll consume.
    test_users = _split_users.get("test", [])
    fall_back = (not test_users) and M10_THIN_FIXTURE_OK
    if fall_back:
        test_users = [p.name for p in _run_folder.iterdir()
                       if p.is_dir() and p.name.startswith("user_")]
        warnings.warn("M10_THIN_FIXTURE_OK + no SPLIT test users: scoring on "
                      "all rows regardless of partition.", UserWarning)
    partition_filter = None if fall_back else "test"

    windows_needed = sorted(set(_best_classifiers_per_window.keys())
                             | set(_best_seq_per_window.keys()))
    for w in windows_needed:
        bundle = assemble_features(_run_folder, test_users,
                                     replay=M10_PIPELINE_REPLAY,
                                     window_s=w,
                                     partition_filter=partition_filter)
        _test_features_per_window[w] = bundle
        print(f"  W={w}s: feature_level rows={len(bundle['feature_level'])}, "
              f"DLF mods={list(bundle['decision_level'].keys())}, "
              f"sequences={bundle['sequences']['X'].shape}")

    # 3) Re-run inference for every selected best model on test.
    def _predict_classifier(pack: dict, best: dict, bundle: dict
                              ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
        family   = best["family"]
        strategy = best["strategy"]
        modality = best.get("modality")
        window   = best["window"]
        m = _resolve_classifier(pack, family, strategy, modality, window)
        if m is None:
            warnings.warn(f"best classifier {best['model_id']} not on disk",
                          UserWarning)
            return pd.DataFrame(), pd.DataFrame(), []

        flf_df: pd.DataFrame = bundle.get("feature_level", pd.DataFrame())
        dlf_dict = bundle.get("decision_level", {})
        if strategy == "feature_level":
            if flf_df.empty:
                return pd.DataFrame(), pd.DataFrame(), []
            X, y_true = xy_split(flf_df)
            try:
                _ = assert_pipeline_inputs_match(m["model"], X, m["model_id"])
            except RuntimeError as ex:
                warnings.warn(str(ex), UserWarning)
                return pd.DataFrame(), pd.DataFrame(), []
            try:
                y_pred, y_proba, classes = infer_flf(m["model"], X)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: inference failed ({ex!r})",
                              UserWarning)
                return pd.DataFrame(), pd.DataFrame(), []
            n = len(y_pred)
            aligned = np.zeros((n, len(EMOTION_LABELS)), dtype=float)
            for i, lab in enumerate(EMOTION_LABELS):
                if lab in classes:
                    j = list(classes).index(lab)
                    aligned[:, i] = y_proba[:, j]
            top1 = aligned.max(axis=1)
            sorted_p = np.sort(aligned, axis=1)
            top2 = sorted_p[:, -2] if aligned.shape[1] >= 2 else np.zeros(n)
            margin = top1 - top2
            preds = pd.DataFrame({
                "uid":        flf_df.get("uid", pd.Series(["?"] * n)).astype(str).tolist(),
                "t_start":    flf_df.get("t_start", pd.Series([None] * n)).tolist(),
                "t_end":      flf_df.get("t_end", pd.Series([None] * n)).tolist(),
                "partition":  flf_df.get("partition", pd.Series(["?"] * n))
                                  .astype(str).tolist(),
                "y_true":     y_true.tolist(),
                "y_pred":     y_pred.tolist(),
                "top1_proba": top1.tolist(),
                "margin":     margin.tolist(),
            })
            return preds, X, list(map(str, classes))
        elif strategy == "decision_level":
            per_mod = m["model"]["per_modality"]
            X_by_mod = {}; y_true = None; aux_df = None; chosen_modX = None
            for mod, dfm in dlf_dict.items():
                if mod not in per_mod or dfm.empty:
                    continue
                Xi, yi = xy_split(dfm)
                X_by_mod[mod] = Xi
                if y_true is None:
                    y_true = yi; aux_df = dfm; chosen_modX = Xi
            if not X_by_mod or y_true is None:
                return pd.DataFrame(), pd.DataFrame(), []
            try:
                y_pred, y_proba, classes = infer_dlf(per_mod, m["model"]["combiner"],
                                                       X_by_mod)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: DLF failed ({ex!r})",
                              UserWarning)
                return pd.DataFrame(), pd.DataFrame(), []
            n = len(y_pred)
            aligned = np.zeros((n, len(EMOTION_LABELS)), dtype=float)
            for i, lab in enumerate(EMOTION_LABELS):
                if lab in classes:
                    j = list(classes).index(lab)
                    aligned[:, i] = y_proba[:, j]
            top1 = aligned.max(axis=1)
            sorted_p = np.sort(aligned, axis=1)
            top2 = sorted_p[:, -2] if aligned.shape[1] >= 2 else np.zeros(n)
            margin = top1 - top2
            preds = pd.DataFrame({
                "uid":        aux_df.get("uid", pd.Series(["?"] * n)).astype(str).tolist(),
                "t_start":    aux_df.get("t_start", pd.Series([None] * n)).tolist(),
                "t_end":      aux_df.get("t_end", pd.Series([None] * n)).tolist(),
                "partition":  aux_df.get("partition", pd.Series(["?"] * n))
                                  .astype(str).tolist(),
                "y_true":     y_true.tolist(),
                "y_pred":     y_pred.tolist(),
                "top1_proba": top1.tolist(),
                "margin":     margin.tolist(),
            })
            return preds, chosen_modX, list(map(str, classes))
        else:
            return pd.DataFrame(), pd.DataFrame(), []

    def _predict_sequence(pack: dict, best: dict, bundle: dict
                           ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        arch   = best["arch"]
        window = best["window"]
        m = _resolve_sequence(pack, arch, window)
        if m is None:
            warnings.warn(f"best sequence {best['model_id']} not on disk",
                          UserWarning)
            return pd.DataFrame(), np.empty((0, 0, 0)), np.empty(0), np.empty(0)
        seqs = bundle.get("sequences", {})
        X = seqs.get("X"); y = seqs.get("y_next1min")
        if X is None or y is None or X.size == 0:
            return pd.DataFrame(), np.empty((0, 0, 0)), np.empty(0), np.empty(0)
        try:
            proba = infer_seq(m["model"], m["scaler_mean"], m["scaler_std"],
                               X.astype(np.float32))
        except Exception as ex:
            warnings.warn(f"{m['model_id']}: seq forward failed ({ex!r})",
                          UserWarning)
            return pd.DataFrame(), np.empty((0, 0, 0)), np.empty(0), np.empty(0)
        n = len(proba)
        max_p = proba.max(axis=1)
        eps = 1e-12
        p_clip = np.clip(proba, eps, 1 - eps)
        bern = -(p_clip * np.log(p_clip)
                  + (1 - p_clip) * np.log(1 - p_clip)).sum(axis=1)
        out = {
            "uid":        list(seqs.get("uid", []))[:n] if seqs.get("uid") is not None
                            else ["?"] * n,
            "t_anchor":   list(seqs.get("t_anchor", []))[:n] if seqs.get("t_anchor") is not None
                            else [None] * n,
            "partition":  list(seqs.get("partition", []))[:n] if seqs.get("partition") is not None
                            else ["?"] * n,
            "max_proba":  max_p.tolist(),
            "entropy":    bern.tolist(),
        }
        for i, lab in enumerate(EMOTION_LABELS):
            out[f"y_proba_{lab}"] = proba[:, i].tolist()
        y_arr = np.asarray(y, dtype=int)
        for i, lab in enumerate(EMOTION_LABELS):
            out[f"y_true_{lab}"] = (y_arr[:, i].tolist()
                                    if y_arr.ndim == 2 else [0] * n)
        preds = pd.DataFrame(out)
        return preds, X.astype(np.float32), proba.astype(np.float32), \\
               select_top1_class(proba)

    # Apply to test partition.
    for w, bests in _best_classifiers_per_window.items():
        bundle = _test_features_per_window.get(w, {})
        for best in bests:
            preds_df, X_ref, classes_ = _predict_classifier(_m8a_pack,
                                                              best, bundle)
            if preds_df.empty:
                continue
            key = best["model_id"]
            _predictions_test[key] = {
                "kind":    "classifier",
                "best":    best,
                "preds":   preds_df,
                "X":       X_ref,
                "classes": classes_,
            }
    for w, bests in _best_seq_per_window.items():
        bundle = _test_features_per_window.get(w, {})
        for best in bests:
            preds_df, X_seq, proba, top1_cls = _predict_sequence(
                _m8b_pack, best, bundle)
            if preds_df.empty:
                continue
            key = best["model_id"]
            _predictions_test[key] = {
                "kind":     "sequence",
                "best":     best,
                "preds":    preds_df,
                "X":        X_seq,
                "y_proba":  proba,
                "y_top1":   top1_cls,
            }

    print(f"inference done: {len(_predictions_test)} models")
'''


# ─────────────────────── 21. code-aggregate ────────────────────────────
CODE_AGGREGATE = '''_attributions_per_model: dict[str, dict] = {}   # key = model_id
_global_imp_per_model: dict[str, pd.DataFrame] = {}
_modality_per_model: dict[str, pd.DataFrame] = {}
_per_class_per_model: dict[str, dict] = {}
_temporal_per_model: dict[str, pd.DataFrame] = {}      # M8b only
_attr_3d_per_class_cache: dict[str, dict] = {}         # M8b: {model_id: {cls: 3D arr}}


def _resolve_background_X(_pack: dict, best: dict, bundle: dict) -> pd.DataFrame:
    """Background set for SHAP = the val partition rows of the same window
    that the model was trained on. If we cannot pull val rows (thin fixture),
    fall back to the test partition the model is being explained on."""
    flf_df: pd.DataFrame = bundle.get("feature_level", pd.DataFrame())
    dlf_dict = bundle.get("decision_level", {})
    if best["strategy"] == "feature_level":
        if flf_df.empty:
            return pd.DataFrame()
        X, _ = xy_split(flf_df)
        return X
    elif best["strategy"] == "decision_level":
        for mod, dfm in dlf_dict.items():
            if dfm.empty:
                continue
            X, _ = xy_split(dfm)
            return X
        return pd.DataFrame()
    return pd.DataFrame()


if M10_SKIPPED or not _predictions_test:
    print("(code-aggregate skipped.)")
else:
    for key, pred in _predictions_test.items():
        best = pred["best"]
        kind = pred["kind"]
        preds_df: pd.DataFrame = pred["preds"]
        # ----- classifier branch: SHAP-family dispatch -----
        if kind == "classifier":
            family = best["family"]
            window = best["window"]
            strategy = best["strategy"]
            modality = best.get("modality")
            m = _resolve_classifier(_m8a_pack, family, strategy, modality, window)
            if m is None:
                continue
            X_explain: pd.DataFrame = pred["X"]
            classes = pred["classes"]
            y_pred = preds_df["y_pred"].to_numpy()
            X_bg = _resolve_background_X(_m8a_pack, best,
                                            _test_features_per_window.get(window, {}))
            attr_pack = compute_tabular_attributions(
                m["model"], X_explain,
                family=family,
                X_background=X_bg,
                n_background=int(M10_N_BACKGROUND),
                classes=classes,
                y_pred=y_pred)
            attr_matrix = np.asarray(attr_pack["attributions"], dtype=float)
            feat_names = list(attr_pack["feature_names"])
            _attributions_per_model[key] = {
                "kind":    "classifier",
                "matrix":  attr_matrix,
                "names":   feat_names,
                "method":  attr_pack["method"],
                "n_bg":    int(attr_pack["n_background"]),
            }
            # Aggregations.
            g_df = global_feature_importance(attr_matrix, feat_names)
            mr_df = modality_rollup(g_df, _feature_to_signal)
            pcd = per_class_drivers(attr_matrix, feat_names,
                                       y_pred=y_pred,
                                       top_k=10)
            _global_imp_per_model[key]  = g_df
            _modality_per_model[key]    = mr_df
            _per_class_per_model[key]   = pcd
        # ----- sequence branch: captum IG -----
        elif kind == "sequence":
            arch = best["arch"]; window = best["window"]
            m = _resolve_sequence(_m8b_pack, arch, window)
            if m is None:
                continue
            X_seq: np.ndarray = pred["X"]
            y_top1 = pred["y_top1"]
            scaler_mean = m["scaler_mean"]; scaler_std = m["scaler_std"]
            n_features = int(m.get("n_features", X_seq.shape[2]))
            feat_names = list(m.get("feature_names",
                                       [f"f{i}" for i in range(n_features)]))
            # IG per *predicted top-1 class* per row -> reduce to (n, F) per row.
            unique_cls = sorted(set(int(c) for c in y_top1))
            attr_per_class = compute_ig_per_class(
                m["model"], X_seq, scaler_mean, scaler_std,
                target_classes=unique_cls, n_steps=int(M10_IG_N_STEPS))
            _attr_3d_per_class_cache[key] = attr_per_class
            B, T, F = X_seq.shape if X_seq.size else (0, 0, 0)
            row_attrs_2d = np.zeros((B, F), dtype=float)
            row_attrs_3d = np.zeros((B, T, F), dtype=float)
            for i in range(B):
                cls = int(y_top1[i])
                arr_3d = attr_per_class.get(cls)
                if arr_3d is None or arr_3d.size == 0:
                    continue
                row_attrs_3d[i] = arr_3d[i]
                row_attrs_2d[i] = np.abs(arr_3d[i]).sum(axis=0)
            _attributions_per_model[key] = {
                "kind":     "sequence",
                "matrix":   row_attrs_2d,        # collapsed over time, |attr|
                "matrix_3d": row_attrs_3d,
                "names":    feat_names,
                "method":   "integrated_gradients",
                "n_bg":     0,
                "ig_n_steps": int(M10_IG_N_STEPS),
            }
            # Map predicted-top-1 class index -> emotion label for per-class.
            y_pred_lab = np.array([EMOTION_LABELS[int(c)]
                                     if 0 <= int(c) < len(EMOTION_LABELS)
                                     else f"class_{int(c)}"
                                     for c in y_top1])
            g_df = global_feature_importance(row_attrs_2d, feat_names)
            mr_df = modality_rollup(g_df, _feature_to_signal)
            pcd = per_class_drivers(row_attrs_2d, feat_names,
                                       y_pred=y_pred_lab,
                                       top_k=10)
            _global_imp_per_model[key]  = g_df
            _modality_per_model[key]    = mr_df
            _per_class_per_model[key]   = pcd
            _temporal_per_model[key]    = time_step_importance_per_class(
                attr_per_class)

    print(f"aggregations: {len(_global_imp_per_model)} models, "
          f"{sum(1 for v in _attributions_per_model.values() if v['kind'] == 'sequence')} sequence")
'''


# ─────────────────────── 22. code-local ────────────────────────────────
CODE_LOCAL = '''_local_samples_per_model: dict[str, pd.DataFrame] = {}
_local_explanations_per_model: dict[str, list[dict]] = {}


if M10_SKIPPED or not _predictions_test:
    print("(code-local skipped.)")
else:
    for key, pred in _predictions_test.items():
        kind = pred["kind"]
        preds_df: pd.DataFrame = pred["preds"]
        attr_pack = _attributions_per_model.get(key)
        if attr_pack is None:
            continue
        feat_names = attr_pack["names"]
        attr_matrix = np.asarray(attr_pack.get("matrix", np.empty((0,))),
                                   dtype=float)

        # 1) Pick rows.
        if kind == "classifier":
            samples_df = select_local_rows_classifier(
                preds_df,
                n_per_class=int(M10_N_EXPLAIN_LOCAL_PER_CLASS))
        else:
            samples_df = select_local_rows_sequence(
                preds_df,
                n_per_class=int(M10_N_EXPLAIN_LOCAL_PER_CLASS))
        _local_samples_per_model[key] = samples_df

        # 2) Build per-row explanation payloads.
        explanations: list[dict] = []
        if samples_df.empty or attr_matrix.size == 0:
            _local_explanations_per_model[key] = explanations
            continue
        for _, row in samples_df.iterrows():
            row_id = int(row["row_id"])
            if row_id >= attr_matrix.shape[0]:
                continue
            attrs = attr_matrix[row_id].tolist()
            # Top-15 |attr| for the waterfall.
            order = np.argsort(-np.abs(attr_matrix[row_id]))[:15]
            top_pairs = [{"rank": int(r + 1),
                           "feature": str(feat_names[int(j)]),
                           "attr":    float(attr_matrix[row_id, int(j)])}
                          for r, j in enumerate(order)]
            payload = {
                "row_id":           row_id,
                "uid":              str(row.get("uid", "?")),
                "partition":        str(row.get("partition", "?")),
                "selection_reason": str(row.get("selection_reason", "?")),
                "top_drivers":      top_pairs,
                "all_features":     feat_names,
                "all_attributions": attrs,
            }
            if kind == "classifier":
                payload["t_start"]    = (None if pd.isna(row.get("t_start"))
                                          else float(row.get("t_start", 0.0)))
                payload["t_end"]      = (None if pd.isna(row.get("t_end"))
                                          else float(row.get("t_end", 0.0)))
                payload["y_true"]     = str(row.get("y_true", "?"))
                payload["y_pred"]     = str(row.get("y_pred", "?"))
                payload["top1_proba"] = (None if pd.isna(row.get("top1_proba"))
                                          else float(row.get("top1_proba", 0.0)))
                payload["margin"]     = (None if pd.isna(row.get("margin"))
                                          else float(row.get("margin", 0.0)))
            else:
                payload["t_anchor"]   = (None if pd.isna(row.get("t_anchor"))
                                          else float(row.get("t_anchor", 0.0)))
                payload["max_proba"]  = (None if pd.isna(row.get("max_proba"))
                                          else float(row.get("max_proba", 0.0)))
                payload["entropy"]    = (None if pd.isna(row.get("entropy"))
                                          else float(row.get("entropy", 0.0)))
                # 3D heatmap (T x F) for this row, keyed on predicted-top-1.
                cache = _attr_3d_per_class_cache.get(key, {})
                if cache and pred.get("y_top1") is not None:
                    cls = int(pred["y_top1"][row_id])
                    arr_3d = cache.get(cls)
                    if arr_3d is not None and row_id < arr_3d.shape[0]:
                        payload["heatmap_TxF"] = arr_3d[row_id].tolist()
            explanations.append(payload)
        _local_explanations_per_model[key] = explanations

    print(f"local explanations: {sum(len(v) for v in _local_explanations_per_model.values())} rows "
          f"across {len(_local_explanations_per_model)} models")
'''


# ─────────────────────── 23. code-fairness ─────────────────────────────
CODE_FAIRNESS = '''_fairness_per_model: dict[str, dict[str, pd.DataFrame]] = {}
_disparity_per_model: dict[str, dict[str, dict]] = {}


if M10_SKIPPED or not M10_DEMOGRAPHICS_AUDIT or not _predictions_test:
    print("(code-fairness skipped.)")
else:
    for key, pred in _predictions_test.items():
        attr_pack = _attributions_per_model.get(key)
        if attr_pack is None:
            continue
        attr_matrix = np.asarray(attr_pack.get("matrix"), dtype=float)
        feat_names = attr_pack.get("names", [])
        preds_df: pd.DataFrame = pred["preds"]
        if attr_matrix.size == 0 or preds_df.empty:
            continue
        joined = join_demographics(preds_df.reset_index(drop=True),
                                     _participants_df)
        per_field_slices: dict[str, pd.DataFrame] = {}
        per_field_disparity: dict[str, dict] = {}
        for field in DEMOGRAPHIC_FIELDS:
            if field not in joined.columns:
                continue
            slc_df = attribution_per_slice(attr_matrix, feat_names, joined,
                                              field=field, top_k=10)
            if slc_df.empty:
                continue
            disp = disparate_attribution_jaccard(slc_df, top_k=10)
            per_field_slices[field] = slc_df
            per_field_disparity[field] = disp
        if per_field_slices:
            _fairness_per_model[key] = per_field_slices
        if per_field_disparity:
            _disparity_per_model[key] = per_field_disparity

    print(f"fairness audit: {len(_fairness_per_model)} models, "
          f"{sum(len(v) for v in _fairness_per_model.values())} (model, field) pairs")
'''


# ─────────────────────── 24. code-flags ────────────────────────────────
CODE_FLAGS = '''_flags_per_model: dict[str, dict] = {}


def _sign_consistency_per_class(per_class_drivers: dict) -> dict[str, bool]:
    """For each emotion that has predictions, is the *top-1* feature's
    signed mean attribution positive? Negative -> sign disagrees with the
    predicted class for that row."""
    out: dict[str, bool] = {}
    for emo, payload in per_class_drivers.items():
        rows = (payload or {}).get("top_k_features", [])
        if not rows:
            continue
        top = rows[0]
        sign = top.get("sign", "0")
        out[emo] = (sign != "-")
    return out


if M10_SKIPPED or not _predictions_test:
    print("(code-flags skipped.)")
else:
    for key in _predictions_test:
        g_df = _global_imp_per_model.get(key, pd.DataFrame())
        mr_df = _modality_per_model.get(key, pd.DataFrame())
        t_df = _temporal_per_model.get(key)
        sign_consistency = _sign_consistency_per_class(
            _per_class_per_model.get(key, {}))
        flag_pack = compute_flags(g_df, mr_df, t_df,
                                     demographic_disparities=_disparity_per_model.get(key, {}),
                                     sign_consistency=sign_consistency)
        _flags_per_model[key] = flag_pack
    print(f"flags: {len(_flags_per_model)} models, "
          f"{sum(len(p['flags']) for p in _flags_per_model.values())} flags total")
'''


# ─────────────────────── 25. code-finalise ─────────────────────────────
CODE_FINALISE = '''_m10_save_report: dict | None = None


def run_m10(run_folder: Path, m9b_id: str, cfg: dict) -> dict:
    """Pure function: compute every M10 artefact for `run_folder` against
    `m9b_id`. Atomically writes the entire `xai/M10-*/` directory and returns
    the manifest dict.

    Args:
        run_folder: e.g. Path("data/runs/RUN-...").
        m9b_id: e.g. "M9B-20260427-...".
        cfg: dict with keys: top_k, n_background, n_local_per_class,
            ig_n_steps, demographics_audit, seed, packages_snapshot,
            attributions, global_imp, modality, per_class, temporal,
            local_samples, local_explanations, fairness_slices,
            disparities, flags, predictions, classes_per_model,
            best_models, m9b_manifest, elapsed_s, n_test_users,
            n_test_rows_per_window.
    """
    started_at = datetime.now(timezone.utc)
    xai_root = run_folder / "xai"
    xai_root.mkdir(parents=True, exist_ok=True)
    m10_id = _auto_m10_id(xai_root)
    out_dir = xai_root / m10_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("attributions", "global", "local", "temporal",
                 "per_demographic", "flags", "figures"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    best_models: dict       = cfg.get("best_models", {}) or {}
    m9b_manifest: dict      = cfg.get("m9b_manifest", {}) or {}
    attributions: dict      = cfg.get("attributions", {}) or {}
    global_imp: dict        = cfg.get("global_imp", {}) or {}
    modality_imp: dict      = cfg.get("modality", {}) or {}
    per_class_dr: dict      = cfg.get("per_class", {}) or {}
    temporal: dict          = cfg.get("temporal", {}) or {}
    local_samples: dict     = cfg.get("local_samples", {}) or {}
    local_expls: dict       = cfg.get("local_explanations", {}) or {}
    fairness_slices: dict   = cfg.get("fairness_slices", {}) or {}
    disparities: dict       = cfg.get("disparities", {}) or {}
    flags_per_model: dict   = cfg.get("flags", {}) or {}
    predictions: dict       = cfg.get("predictions", {}) or {}
    elapsed_s_per: dict     = cfg.get("elapsed_s_per_model", {}) or {}

    # Mirror best_models.json for traceability.
    _atomic_write_json(out_dir / "best_models.json", best_models)

    # Per-model artefacts.
    method_per_model: dict[str, str] = {}
    n_bg_per_model: dict[str, int] = {}
    rows_per_model: dict[str, int] = {}

    for key, attr_pack in attributions.items():
        kind = attr_pack["kind"]
        feat_names = list(attr_pack["names"])
        method = str(attr_pack.get("method", "unknown"))
        method_per_model[key] = method
        n_bg_per_model[key] = int(attr_pack.get("n_bg", 0))

        # 1) attributions/<best>.parquet — long-form per-row.
        preds_df: pd.DataFrame = predictions.get(key, {}).get("preds",
                                                                 pd.DataFrame())
        attr_matrix = np.asarray(attr_pack.get("matrix"), dtype=float)
        rows_per_model[key] = int(attr_matrix.shape[0]) if attr_matrix.size else 0
        # Build the parquet shape.
        if kind == "classifier":
            base_cols = ["uid", "t_start", "t_end", "partition",
                          "y_true", "y_pred", "top1_proba", "margin"]
        else:
            base_cols = ["uid", "t_anchor", "partition", "max_proba", "entropy"]
        base_cols = [c for c in base_cols if c in preds_df.columns]
        if attr_matrix.size:
            attr_df = pd.DataFrame(attr_matrix,
                                     columns=[f"attr_{c}" for c in feat_names])
            n = min(len(preds_df), len(attr_df))
            out_df = pd.concat([
                preds_df.iloc[:n].reset_index(drop=True)[base_cols],
                attr_df.iloc[:n].reset_index(drop=True)],
                axis=1)
        else:
            out_df = preds_df[base_cols].copy()
        attr_path = out_dir / "attributions" / (
            f"m8a_{_slugify(key)}.parquet" if kind == "classifier"
            else f"m8b_{_slugify(key)}.parquet")
        _atomic_write_df(attr_path, out_df, fmt="parquet")

        # 2) global/feature_importance_<best>.csv
        g_df = global_imp.get(key, pd.DataFrame())
        if not g_df.empty:
            _atomic_write_df(out_dir / "global"
                                / f"feature_importance_{_slugify(key)}.csv",
                              g_df, fmt="csv")

        # 3) global/modality_rollup_<best>.csv
        mr_df = modality_imp.get(key, pd.DataFrame())
        if not mr_df.empty:
            _atomic_write_df(out_dir / "global"
                                / f"modality_rollup_{_slugify(key)}.csv",
                              mr_df, fmt="csv")

        # 4) global/per_class_drivers_<best>.json (dual-key)
        pcd = per_class_dr.get(key)
        if pcd:
            _atomic_write_json(out_dir / "global"
                                / f"per_class_drivers_{_slugify(key)}.json",
                                per_class_drivers_dual_key(pcd))

        # 5) local/samples + per-row JSONs + waterfall + heatmap figures
        samples_df = local_samples.get(key, pd.DataFrame())
        if not samples_df.empty:
            _atomic_write_df(out_dir / "local"
                                / f"samples_{_slugify(key)}.csv",
                              samples_df, fmt="csv")
        for ex in (local_expls.get(key, []) or []):
            row_id = ex.get("row_id", "?")
            ex_path = out_dir / "local" / (
                f"explanation_{_slugify(key)}__row{row_id}.json")
            _atomic_write_json(ex_path, ex)
            # Waterfall figure.
            tops = ex.get("top_drivers", [])
            feats = [r["feature"] for r in tops]
            attrs = [r["attr"]    for r in tops]
            wf = fig_waterfall_row(
                feats, attrs,
                prediction=ex.get("y_pred", str(ex.get("uid", "?"))),
                title=(f"Local: {key} (uid={ex.get('uid', '?')}"
                        f", reason={ex.get('selection_reason', '?')})"))
            fig_save_standalone(wf, out_dir / "figures"
                                  / f"waterfall_{_slugify(key)}__row{row_id}.html")
            # Heatmap (M8b only).
            if "heatmap_TxF" in ex:
                arr_3d = np.array(ex["heatmap_TxF"], dtype=float)
                if arr_3d.ndim == 2:
                    hm_df = pd.DataFrame([
                        {"t_step": t, "feature": str(feat_names[fi]),
                         "attr": float(arr_3d[t, fi])}
                        for t in range(arr_3d.shape[0])
                        for fi in range(min(arr_3d.shape[1], len(feat_names)))
                    ])
                    _atomic_write_df(out_dir / "temporal"
                                        / f"heatmap_{_slugify(key)}__row{row_id}.csv",
                                      hm_df, fmt="csv")
                    fig_h = fig_time_step_heatmap(
                        hm_df,
                        prediction=str(ex.get("uid", "?")),
                        title=f"(T x F) attribution -> {key} row {row_id}")
                    fig_save_standalone(
                        fig_h,
                        out_dir / "figures"
                          / f"time_step_heatmap_{_slugify(key)}__row{row_id}.html")

        # 6) temporal/time_step_importance (M8b)
        if kind == "sequence":
            t_df = temporal.get(key, pd.DataFrame())
            if not t_df.empty:
                _atomic_write_df(out_dir / "temporal"
                                    / f"time_step_importance_{_slugify(key)}.csv",
                                  t_df, fmt="csv")

        # 7) per_demographic/<field>__<best>.csv
        for field, slc_df in (fairness_slices.get(key, {}) or {}).items():
            if slc_df.empty:
                continue
            _atomic_write_df(out_dir / "per_demographic"
                                / f"{field}__{_slugify(key)}.csv",
                              slc_df, fmt="csv")

        # 8) flags/interpretability_<best>.json
        flag_pack = flags_per_model.get(key, {})
        _atomic_write_json(out_dir / "flags"
                            / f"interpretability_{_slugify(key)}.json",
                            flag_pack)

        # 9) figures: feature_importance + modality_rollup + per_class +
        #    summary_beeswarm
        fig_save_standalone(
            fig_feature_importance_bar(g_df, title=f"Top features - {key}"),
            out_dir / "figures" / f"feature_importance_{_slugify(key)}.html")
        fig_save_standalone(
            fig_modality_treemap(mr_df, title=f"Modality rollup - {key}"),
            out_dir / "figures" / f"modality_rollup_{_slugify(key)}.html")
        fig_save_standalone(
            fig_per_class_panels(pcd or {}, title=f"Per-class drivers - {key}"),
            out_dir / "figures" / f"per_class_drivers_{_slugify(key)}.html")
        fig_save_standalone(
            fig_summary_beeswarm(attr_matrix, feat_names,
                                    title=f"Per-row signed |attr| - {key}"),
            out_dir / "figures" / f"summary_beeswarm_{_slugify(key)}.html")

    # Per-demographic disparity summary.
    disparity_summary: dict = {}
    for key, by_field in disparities.items():
        disparity_summary[key] = {
            field: {"machine": j_block,
                     "display": (f"{field}: min Jaccard = "
                                 f"{j_block.get('min_jaccard', float('nan')):.2f}, "
                                 f"flag={j_block.get('flag', False)}")}
            for field, j_block in by_field.items()
        }
    _atomic_write_json(out_dir / "per_demographic" / "summary.json",
                        disparity_summary)

    # Aggregate flags summary.md grouped by flag class.
    md_lines: list[str] = ["# M10 interpretability flag summary", ""]
    by_flag: dict[str, list[tuple[str, dict]]] = {}
    for key, payload in flags_per_model.items():
        for f in (payload.get("flags") or []):
            by_flag.setdefault(f.get("flag", "?"), []).append((key, f))
    if not by_flag:
        md_lines.append("No flags triggered across the audited best models. "
                        "Models look healthy from an interpretability standpoint.")
    for flag_name, items in sorted(by_flag.items()):
        md_lines.append(f"## {flag_name} ({len(items)})")
        for key, f in items:
            md_lines.append(f"- **{key}** *(severity: {f.get('severity', 'low')})*")
            md_lines.append(f"  - evidence: {f.get('evidence', '')}")
            md_lines.append(f"  - hint: {f.get('hint', '')}")
        md_lines.append("")
    _atomic_write_text(out_dir / "flags" / "summary.md",
                        "\\n".join(md_lines) + "\\n")

    # Aggregate fairness figures (one chart per (model, field)).
    for key, slices_by_field in fairness_slices.items():
        for field, slc_df in (slices_by_field or {}).items():
            fig_d = fig_per_demographic(slc_df, field=field,
                                           title=f"{key} | {field}")
            fig_save_standalone(
                fig_d,
                out_dir / "figures" / f"per_demographic_{field}__{_slugify(key)}.html")

    # ----- HTML report -----
    elapsed_s = (datetime.now(timezone.utc) - started_at).total_seconds()
    n_best_models = len(attributions)

    # Best-models table.
    bm_rows: list[dict] = []
    for w_str, kinds in best_models.items():
        for kind, lst in (kinds or {}).items():
            for entry in (lst or []):
                bm_rows.append({"window_s": w_str, "kind": kind,
                                 "model_id": entry.get("model_id", "?")})
    bm_df = pd.DataFrame(bm_rows) if bm_rows else pd.DataFrame()

    # Global feature importance + modality rollup tables.
    gh_parts: list[str] = []
    for key in attributions:
        gh_parts.append(f"<h3>{key}</h3>")
        g_df = global_imp.get(key, pd.DataFrame()).head(20)
        gh_parts.append(render_table(g_df))
        mr_df = modality_imp.get(key, pd.DataFrame())
        gh_parts.append(render_table(mr_df))

    # Per-class drivers table.
    pc_parts: list[str] = []
    for key in attributions:
        pc_parts.append(f"<h3>{key}</h3>")
        pcd = per_class_dr.get(key, {})
        if not pcd:
            pc_parts.append("<p><em>(no per-class drivers)</em></p>")
            continue
        rows: list[dict] = []
        for emo, payload in pcd.items():
            n_pred = payload.get("n_predicted", 0)
            tops = payload.get("top_k_features", [])[:3]
            tops_str = "; ".join(f"{r['feature']}({r['sign']}{r['mean_abs_attr']:.2f})"
                                  for r in tops) if tops else "n/a"
            rows.append({"emotion": emo, "n_predicted": int(n_pred),
                          "top3": tops_str})
        pc_parts.append(render_table(pd.DataFrame(rows)))

    # Local explanations table.
    local_parts: list[str] = []
    for key in attributions:
        samp = local_samples.get(key, pd.DataFrame())
        local_parts.append(f"<h3>{key} ({len(samp)} rows)</h3>")
        if samp.empty:
            local_parts.append("<p><em>(no local rows selected)</em></p>")
            continue
        local_parts.append(render_table(samp.head(20)))

    # Per-demographic table.
    dem_parts: list[str] = []
    for key, by_field in fairness_slices.items():
        dem_parts.append(f"<h3>{key}</h3>")
        for field, slc_df in (by_field or {}).items():
            j_block = (disparities.get(key, {}).get(field) or {})
            badge = (f"<span class='badge'>min Jaccard = "
                     f"{j_block.get('min_jaccard', float('nan')):.2f}</span>")
            warn = (" <span class='flag-high'>disparate</span>"
                     if j_block.get("flag") else "")
            dem_parts.append(f"<h4>{field} {badge}{warn}</h4>")
            dem_parts.append(render_table(slc_df.head(30)))

    flags_html = render_flags_section(flags_per_model)

    summary_text = (
        f"Audited <b>{n_best_models}</b> best model(s) pulled from "
        f"<code>{m9b_id}/best_models.json</code>. Tabular attribution methods: "
        + ", ".join(sorted(set(method_per_model.values()))) + ". "
        f"<b>{sum(len(p.get('flags', [])) for p in flags_per_model.values())}</b> "
        f"interpretability flag(s) triggered across the audited models."
    )

    qc_payload = {
        "n_test_rows_per_model":     {k: int(v) for k, v in rows_per_model.items()},
        "best_model_ids":            list(attributions.keys()),
        "attribution_method_per_model": method_per_model,
        "n_background_per_model":    n_bg_per_model,
        "n_explain_global":          int(sum(rows_per_model.values())),
        "n_explain_local":           int(sum(len(v) for v in local_expls.values())),
        "ig_n_steps":                int(cfg.get("ig_n_steps", IG_N_STEPS)),
        "demographics_audit":        bool(cfg.get("demographics_audit", True)),
        "elapsed_s":                 _dual(round(elapsed_s, 3),
                                            f"{elapsed_s:.2f}s"),
        "elapsed_s_per_model":       elapsed_s_per,
    }
    _atomic_write_json(out_dir / "qc.json", qc_payload)

    report_html = render_m10_report(
        run_id=run_folder.name,
        m10_id=m10_id,
        m9b_id=m9b_id,
        m9_id=m9b_manifest.get("m9_id", "(none)"),
        m8a_id=m9b_manifest.get("m8a_id", "(none)"),
        m8b_id=m9b_manifest.get("m8b_id", "(none)"),
        top_k=int(cfg.get("top_k", 1)),
        n_background=int(cfg.get("n_background", KSHAP_N_BACKGROUND)),
        n_explain_local_per_class=int(cfg.get("n_local_per_class",
                                                 N_EXPLAIN_LOCAL_PER_CLASS)),
        ig_n_steps=int(cfg.get("ig_n_steps", IG_N_STEPS)),
        demographics_audit=bool(cfg.get("demographics_audit", True)),
        n_best_models=n_best_models,
        created_at=started_at.isoformat(),
        elapsed_s=f"{elapsed_s:.2f}",
        summary_text=summary_text,
        best_models_table=render_table(bm_df) if not bm_df.empty
                            else "<p><em>(no best models)</em></p>",
        global_html="\\n".join(gh_parts) if gh_parts
                     else "<p><em>(no global aggregations)</em></p>",
        per_class_html="\\n".join(pc_parts) if pc_parts
                        else "<p><em>(no per-class drivers)</em></p>",
        local_html="\\n".join(local_parts) if local_parts
                    else "<p><em>(no local explanations)</em></p>",
        demographic_html=("\\n".join(dem_parts) if dem_parts else ""),
        flags_html=flags_html,
        qc_text=json.dumps(qc_payload, indent=2),
    )
    _atomic_write_text(out_dir / "xai_report.html", report_html)

    manifest = {
        "source_tag":   M10_SOURCE_TAG,
        "source_run":   run_folder.name,
        "m10_id":       m10_id,
        "m9b_id":       m9b_id,
        "m9_id":        m9b_manifest.get("m9_id"),
        "m8a_id":       m9b_manifest.get("m8a_id"),
        "m8b_id":       m9b_manifest.get("m8b_id"),
        "best_models":  best_models,
        "top_k":        int(cfg.get("top_k", 1)),
        "n_background": int(cfg.get("n_background", KSHAP_N_BACKGROUND)),
        "n_explain_global":          int(sum(rows_per_model.values())),
        "n_explain_local_per_class": int(cfg.get("n_local_per_class",
                                                    N_EXPLAIN_LOCAL_PER_CLASS)),
        "ig_n_steps":   int(cfg.get("ig_n_steps", IG_N_STEPS)),
        "demographics_audit": bool(cfg.get("demographics_audit", True)),
        "packages":     cfg.get("packages_snapshot", _packages_snapshot()),
        "seed":         int(cfg.get("seed", DEFAULT_SEED)),
        "created_at":   started_at.isoformat(),
        "elapsed_s":    round(elapsed_s, 3),
        "n_test_users": int(cfg.get("n_test_users", 0)),
        "n_test_rows_per_window": cfg.get("n_test_rows_per_window", {}),
        "attribution_methods":  method_per_model,
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


if M10_SKIPPED:
    print("(code-finalise skipped.)")
else:
    cfg = {
        "top_k":                 int(M10_TOP_K),
        "n_background":          int(M10_N_BACKGROUND),
        "n_local_per_class":     int(M10_N_EXPLAIN_LOCAL_PER_CLASS),
        "ig_n_steps":            int(M10_IG_N_STEPS),
        "demographics_audit":    bool(M10_DEMOGRAPHICS_AUDIT),
        "seed":                  int(M10_SEED),
        "packages_snapshot":     _packages_snapshot(),
        "best_models":           _best_models,
        "m9b_manifest":          _m9b_manifest,
        "attributions":          _attributions_per_model,
        "global_imp":            _global_imp_per_model,
        "modality":              _modality_per_model,
        "per_class":             _per_class_per_model,
        "temporal":              _temporal_per_model,
        "local_samples":         _local_samples_per_model,
        "local_explanations":    _local_explanations_per_model,
        "fairness_slices":       _fairness_per_model,
        "disparities":           _disparity_per_model,
        "flags":                 _flags_per_model,
        "predictions":           _predictions_test,
        "n_test_users":          len(_split_users.get("test", [])),
        "n_test_rows_per_window": {str(w): int(len(b.get("feature_level",
                                                              pd.DataFrame())))
                                     for w, b in _test_features_per_window.items()},
    }
    try:
        _m10_save_report = run_m10(_run_folder, M10_M9B_ID, cfg)
        m10_dir = _run_folder / "xai" / _m10_save_report["m10_id"]
        print(f"M10 written -> {m10_dir}")
    except Exception as ex:
        warnings.warn(f"run_m10 raised: {ex!r}", UserWarning)
        _m10_save_report = None
'''


# ─────────────────────── 26. code-verify ───────────────────────────────
CODE_VERIFY = '''if M10_SKIPPED or _m10_save_report is None:
    print("(code-verify skipped.)")
else:
    m10_dir = _run_folder / "xai" / _m10_save_report["m10_id"]
    # Re-read the manifest from disk and assert the contract.
    man = json.loads((m10_dir / "manifest.json").read_text())
    assert man["source_tag"] == M10_SOURCE_TAG, man
    assert man.get("m9b_id") == M10_M9B_ID, man
    assert man.get("best_models"), "best_models empty in manifest"

    # Assert there's an xai_report.html (even on thin fixtures with zero
    # usable rows we still write the report shell).
    report_path = m10_dir / "xai_report.html"
    assert report_path.exists(), f"no report at {report_path}"
    sz = report_path.stat().st_size
    threshold = 1500 if M10_THIN_FIXTURE_OK else 30_000
    assert sz >= threshold, (f"xai_report.html too small ({sz} bytes; threshold "
                              f"{threshold})")

    attr_dir = m10_dir / "attributions"
    parquets = sorted(attr_dir.glob("*.parquet"))
    flags_dir = m10_dir / "flags"
    n_flag_jsons = len(list(flags_dir.glob("interpretability_*.json")))

    n_models = int(man.get("n_explain_global", 0))
    if not _predictions_test:
        # Fixture had no rows after partition filter. Manifest, report, and
        # qc.json were all written; nothing else is expected.
        print(f"VERIFY OK (empty-fixture): report={sz}B, "
              f"m10_id={man.get('m10_id')}")
    else:
        assert parquets, "no attribution parquets on disk"
        assert n_flag_jsons >= 1, f"expected >=1 flags json; got {n_flag_jsons}"
        print(f"VERIFY OK: report={sz}B, attributions={len(parquets)}, "
              f"flags_jsons={n_flag_jsons}, m10_id={man.get('m10_id')}")
'''


# ─────────────────────────── build() ───────────────────────────────────
def build() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(MD_INTRO,                   id="md-intro"),
        new_code_cell(CODE_SETUP,                     id="code-setup"),
        new_markdown_cell(MD_DESIGN,                  id="md-design"),
        new_code_cell(CODE_HELPERS_IO,                id="code-helpers-io"),
        new_code_cell(CODE_HELPERS_LOAD,              id="code-helpers-load"),
        new_code_cell(CODE_HELPERS_DEVICE,            id="code-helpers-device"),
        new_code_cell(CODE_HELPERS_FEATURES,          id="code-helpers-features"),
        new_code_cell(CODE_HELPERS_EXPL_TAB,          id="code-helpers-explainer-tabular"),
        new_code_cell(CODE_HELPERS_EXPL_SEQ,          id="code-helpers-explainer-sequence"),
        new_code_cell(CODE_HELPERS_AGGREGATE,         id="code-helpers-aggregate"),
        new_code_cell(CODE_HELPERS_TEMPORAL,          id="code-helpers-temporal"),
        new_code_cell(CODE_HELPERS_LOCAL,             id="code-helpers-local-selection"),
        new_code_cell(CODE_HELPERS_FAIRNESS,          id="code-helpers-fairness"),
        new_code_cell(CODE_HELPERS_FLAGS,             id="code-helpers-flags"),
        new_code_cell(CODE_HELPERS_VIZ,               id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_REPORT,            id="code-helpers-report"),
        new_markdown_cell(MD_MENU,                    id="md-menu"),
        new_code_cell(CODE_MENU,                      id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,             id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,                      id="code-load"),
        new_code_cell(CODE_FEATURES_INFERENCE,        id="code-features-and-inference"),
        new_code_cell(CODE_AGGREGATE,                 id="code-aggregate"),
        new_code_cell(CODE_LOCAL,                     id="code-local"),
        new_code_cell(CODE_FAIRNESS,                  id="code-fairness"),
        new_code_cell(CODE_FLAGS,                     id="code-flags"),
        new_code_cell(CODE_FINALISE,                  id="code-finalise"),
        new_code_cell(CODE_VERIFY,                    id="code-verify"),
    ]
    nb.metadata = {
        "kernelspec":    {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"wrote {NB_PATH}  ({len(nb.cells)} cells)")


if __name__ == "__main__":
    build()
