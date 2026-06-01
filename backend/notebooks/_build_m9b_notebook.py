"""One-shot builder for 09b_M9b_confidence.ipynb.

Mirrors the M9 builder pattern: nbformat one-shot write, ~25 cells.
Run:  py -3 -X utf8 backend/notebooks/_build_m9b_notebook.py
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "09b_M9b_confidence.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 09b · M9b Confidence — calibration audit on the best model

**What M9b produces.** A per-run `confidence/M9B-*/` directory containing per-row probabilities for the top-ranked model per (window × kind), confidence statistics (top-1 probability, margin, predictive entropy), calibration metrics (ECE / MCE / Brier / NLL + reliability diagrams), selective-prediction analysis (risk-coverage curves, AURC, selective accuracy at thresholds), per-class and per-demographic confidence breakdown, and a rule-based **post-hoc calibration recommendation** (Platt vs isotonic vs identity) per best model.

**Inputs (read-only):**
- `data/runs/<run>/eval/M9-*/comparison/ranking_<W>s.csv` — pick `rank == 1` per window for the best classifier
- `data/runs/<run>/eval/M9-*/comparison/arch_comparison.csv` — pick best M8b arch per window
- `data/runs/<run>/eval/M9-*/manifest.json` — points at the M8a / M8b ids that produced the rankings
- `data/runs/<run>/models/M8A-*/` and `M8B-*/` — saved pipelines / `best.pt` for re-running inference
- `data/runs/<run>/user_<uid>/features/FE-*/` — test features (reused via M9's `assemble_test_features`)
- `data/runs/<run>/splits/SPLIT-*/manifest.json` — `global.users.{val, test}` for fitting Platt/isotonic
- `data/runs/<run>/participants.csv` — demographics join for per-slice confidence

**Why M9b is its own notebook.** M9 ranks every model. M9b drills into the *winner* — persisting per-row probabilities (M9 does not), running a calibration audit (M9 does not), and emitting selective-prediction recommendations (M9 does not). The two notebooks are sister modules: M9 = breadth, M9b = depth.

**Calibration recommendation engine.** Each best model's reliability profile is mapped to a class — `well_calibrated` / `mildly_miscalibrated` / `severely_miscalibrated` / `over_confident` / `under_confident` / `disparate_per_demographic` — and a recommended post-hoc method (`none` / `platt` / `isotonic` / `temperature` / `per_slice_platt`) is emitted. When `M9B_FIT_CALIBRATOR=True`, M9b actually fits Platt / isotonic on val and rescores test, persisting the joblib for offline review.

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

M9B_SOURCE_TAG = "m9b_v1"

DEFAULT_SEED = 42
N_RELIABILITY_BINS = 15
COVERAGE_THRESHOLDS = (0.5, 0.7, 0.9)
AGE_BRACKETS = [(5, 8), (9, 11), (12, 15)]
DEMOGRAPHIC_FIELDS = ("gender", "ethnicity", "severity", "communication", "age_bracket")

# Calibration recommendation thresholds.
TH_WELL_CALIBRATED   = 0.05    # ECE below this -> "none"
TH_MILDLY_MISCAL     = 0.10    # ECE between TH_WELL and this -> "platt"
TH_OVER_CONFIDENCE   = 0.10    # high-bin acc < bin_mid - TH -> "temperature"
TH_DISPARATE_ECE     = 0.05    # max-min ECE across demographic slices
TH_AURC_USEFUL       = 0.10
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## Design

### Seven analytical sections

1. **Best-model selection** — read M9's `comparison/ranking_<W>s.csv` (pick `rank == 1` per window) and `comparison/arch_comparison.csv` (pick best M8b arch per window). Top-K toggle (default 1) for researchers who want to compare top-3 calibration profiles side-by-side.
2. **Per-row probability persistence** — re-run inference on the test partition for every selected best model. Write each row to a parquet alongside the row's top-1 probability, top-2 margin, and predictive entropy.
3. **Calibration audit** — per-model ECE / MCE / Brier / NLL + reliability bins. M8b multi-label models also get per-emotion (one-vs-rest) ECE.
4. **Selective prediction** — per-model risk-coverage curve, AURC, and selective accuracy at coverage = 0.5 / 0.7 / 0.9. Foundation for the M10 abstention policy.
5. **Per-class confidence** — mean top-1 + frac_high_conf + over-confident flag per emotion. Catches the "model is loud about Happy but quiet about SIB" failure mode.
6. **Per-demographic confidence** — per-slice mean top-1 + per-slice ECE per demographic field. Disparate-confidence flagged when max-min ECE > 0.05.
7. **Calibration recommendation** — rule-based mapping `(ECE, MCE, high-bin acc, demographic spread) -> {none, platt, isotonic, temperature, per_slice_platt}`. Optional fitting of the recommended calibrator (Platt / isotonic on val, rescore test).

### Output layout

```text
data/runs/<run_id>/confidence/M9B-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                    # source_tag="m9b_v1", source_run, m9_id, m8a_id, m8b_id, ...
  confidence_report.html           # primary deliverable
  best_models.json                 # which model_id is rank=1 per (window, kind)
  predictions/
    m8a_<family>_<strategy>_<W>s.parquet
    m8b_<arch>_<W>s.parquet
  confidence/summary_<best>_<W>s.json
  calibration/
    metrics_<best>_<W>s.json       # dual-key ECE, MCE, Brier, NLL
    reliability_<best>_<W>s.csv
  coverage/
    risk_coverage_<best>_<W>s.csv
    aurc_<best>_<W>s.json          # dual-key AURC + selective_accuracy@thresholds
  per_class/confidence_<best>_<W>s.csv
  per_demographic/
    confidence_<demographic>__<best>_<W>s.csv
    summary.json
  recommendations/
    calibration_<best>_<W>s.json   # method, reason, pre_ece, post_ece, delta_ece
    summary.md
  fitted_calibrators/<best>_<W>.joblib   # only when M9B_FIT_CALIBRATOR=True
  figures/*.html
  qc.json
```

### Reuse from M9

`SoftVoteCombiner`, `StackingLRCombiner`, `load_m8a_artifacts`, `load_m8b_artifacts`, `assemble_test_features`, `xy_split`, `assert_pipeline_inputs_match`, `infer_flf`, `infer_dlf`, `infer_seq` are copied verbatim from `_build_m9_notebook.py` so M9b doesn't depend on M9 being importable as a module. M9b is the *second* consumer for these helpers — when M10 arrives the lift to `backend/core/` becomes a small follow-up PR.
"""


# ─────────────────────────── 4. code-helpers-io ────────────────────────
CODE_HELPERS_IO = '''_LONG_PATH_PREFIX = "\\\\\\\\?\\\\"


def _long_path(path: Path) -> str:
    # On Windows, prefix absolute paths whose resolved length > 240 chars
    # with \\\\?\\ so `open` / `to_csv` bypass the legacy 260-char MAX_PATH.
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


def _auto_m9b_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"M9B-{stamp}-*")] if base.exists() else []
    return f"M9B-{stamp}-{len(existing) + 1:04d}"


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "torch",
                 "plotly", "jinja2", "joblib"):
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


def _fmt_pvalue(p: float) -> str:
    if p != p:        # NaN
        return "n/a"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.3g}"
'''


# ─────────────────────────── 5. code-helpers-load ──────────────────────
# Verbatim reuse of the M8 model classes + M9 loaders so M9b doesn't depend on
# either notebook being importable.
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
        """Bidirectional RNN -> last-step hidden -> MLP head -> 13 logits."""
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
    """Load every trained M8a model from disk into a flat registry."""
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
    """Load every trained M8b sequence model from disk into a flat registry."""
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
    """Read SPLIT-* manifest's `global.users.{train, val, test}` lists."""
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


def load_m9_rankings(run_folder: Path, m9_id: str
                      ) -> dict[str, Any]:
    """Read M9's comparison/ranking_<W>s.csv and arch_comparison.csv files."""
    eval_dir = run_folder / "eval" / m9_id
    cmp_dir = eval_dir / "comparison"
    rankings: dict[int, pd.DataFrame] = {}
    arch_df = pd.DataFrame()
    if not cmp_dir.exists():
        warnings.warn(f"M9 comparison dir missing: {cmp_dir}", UserWarning)
        return {"rankings": rankings, "arch": arch_df, "eval_dir": str(eval_dir)}
    for p in sorted(cmp_dir.glob("ranking_*.csv")):
        try:
            stem = p.stem  # "ranking_15s"
            w = int(stem.replace("ranking_", "").replace("s", ""))
            df = pd.read_csv(p)
            if not df.empty:
                rankings[w] = df
        except Exception as ex:
            warnings.warn(f"failed to read {p}: {ex!r}", UserWarning)
    arch_p = cmp_dir / "arch_comparison.csv"
    if arch_p.exists():
        try:
            arch_df = pd.read_csv(arch_p)
        except Exception as ex:
            warnings.warn(f"failed to read arch_comparison: {ex!r}", UserWarning)
    return {"rankings": rankings, "arch": arch_df, "eval_dir": str(eval_dir)}


def load_m9_manifest(run_folder: Path, m9_id: str) -> dict:
    p = run_folder / "eval" / m9_id / "manifest.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


print("code-helpers-load OK")
'''


# ───────────────────── 6. code-helpers-pipeline-replay ────────────────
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
print(f"M9b: torch device  = {_DEVICE}")
print(f"M9b: ORT providers = {_pick_ort_providers()}")
'''


CODE_HELPERS_REPLAY = '''CANONICAL_RAW_COLS = ("timestamp_s", "EDA_uS", "BVP_nT", "ST_degC",
                       "ACC_X_g", "ACC_Y_g", "ACC_Z_g")


def _validate_raw_combined(combined_csv: Path) -> dict:
    if not combined_csv.exists():
        raise RuntimeError(f"raw signals missing for replay: {combined_csv}")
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
    the requested partition. Mirrors M9 verbatim — supports val (for
    Platt/isotonic fitting) as well as test.
    """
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
'''


# ───────────────────── 7. code-helpers-inference ──────────────────────
CODE_HELPERS_INFERENCE = '''def _safe_predict_proba(pipe: Any, X: pd.DataFrame, classes: list[str]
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


def build_m8a_predictions_df(*, uid, t_start, t_end, partition,
                              y_true, y_pred, y_proba, classes,
                              target_label=None) -> pd.DataFrame:
    """One row per test prediction with derived confidence columns."""
    n = len(y_pred)
    if n == 0:
        return pd.DataFrame()
    aligned = np.zeros((n, len(EMOTION_LABELS)), dtype=float)
    for i, lab in enumerate(EMOTION_LABELS):
        if lab in classes:
            j = list(classes).index(lab)
            aligned[:, i] = y_proba[:, j]
    top1 = aligned.max(axis=1)
    sorted_p = np.sort(aligned, axis=1)
    top2 = sorted_p[:, -2] if aligned.shape[1] >= 2 else np.zeros(n)
    margin = top1 - top2
    p_safe = np.clip(aligned, 1e-12, 1.0)
    entropy = -(p_safe * np.log(p_safe)).sum(axis=1)
    out = {
        "uid":          list(uid)          if uid is not None else ["?"] * n,
        "t_start":      list(t_start)      if t_start is not None else [None] * n,
        "t_end":        list(t_end)        if t_end is not None else [None] * n,
        "partition":    list(partition)    if partition is not None else ["?"] * n,
        "target_label": list(target_label) if target_label is not None else list(y_true),
        "y_true":       list(y_true),
        "y_pred":       list(y_pred),
        "top1_proba":   top1.tolist(),
        "margin":       margin.tolist(),
        "entropy":      entropy.tolist(),
    }
    for i, lab in enumerate(EMOTION_LABELS):
        out[f"p_{lab}"] = aligned[:, i].tolist()
    return pd.DataFrame(out)


def build_m8b_predictions_df(*, uid, t_anchor, partition,
                              y_true, y_proba) -> pd.DataFrame:
    """One row per test sequence. Multi-label: per-emotion truth + proba +
    max_proba + entropy across the joint distribution."""
    n = len(y_proba)
    if n == 0:
        return pd.DataFrame()
    p_safe = np.clip(y_proba, 1e-12, 1.0 - 1e-12)
    # Bernoulli entropy summed across emotions (each emotion is one binary head).
    bern_entropy = -(p_safe * np.log(p_safe)
                     + (1 - p_safe) * np.log(1 - p_safe)).sum(axis=1)
    max_p = y_proba.max(axis=1)
    out: dict[str, Any] = {
        "uid":       (list(uid) if uid is not None and len(uid) == n
                      else ["?"] * n),
        "t_anchor":  (list(t_anchor) if t_anchor is not None and len(t_anchor) == n
                      else [None] * n),
        "partition": (list(partition) if partition is not None and len(partition) == n
                      else ["?"] * n),
        "max_proba": max_p.tolist(),
        "entropy":   bern_entropy.tolist(),
    }
    y_true_arr = np.asarray(y_true, dtype=int)
    for i, lab in enumerate(EMOTION_LABELS):
        out[f"y_true_{lab}"]  = y_true_arr[:, i].tolist() if y_true_arr.ndim == 2 else [0] * n
        out[f"y_proba_{lab}"] = y_proba[:, i].tolist()
    return pd.DataFrame(out)
'''


# ───────────────────── 8. code-helpers-best-model ─────────────────────
CODE_HELPERS_BEST = '''def pick_best(ranking_df: pd.DataFrame, top_k: int = 1) -> list[dict]:
    """Pick the top_k rows from a M9 ranking_<W>s.csv DataFrame.

    Each row carries family / strategy / modality / window / model_id +
    test_macro_f1. Returns at most top_k entries (skipping rows with NaN
    test_macro_f1)."""
    if ranking_df.empty or "rank" not in ranking_df.columns:
        return []
    df = ranking_df.dropna(subset=["test_macro_f1"]) \\
                    .sort_values("rank", ascending=True) \\
                    .head(int(top_k))
    out = []
    for _, r in df.iterrows():
        out.append({
            "kind":     "classifier",
            "rank":     int(r["rank"]),
            "family":   str(r.get("family", "")),
            "strategy": str(r.get("strategy", "")),
            "modality": (None if pd.isna(r.get("modality"))
                          else str(r.get("modality"))),
            "window":   int(r.get("window", 0)),
            "model_id": str(r.get("model_id", "")),
            "test_macro_f1": float(r.get("test_macro_f1", float("nan"))),
        })
    return out


def pick_best_arch(arch_df: pd.DataFrame, top_k: int = 1) -> dict[int, list[dict]]:
    """Pick the top_k arch per window from arch_comparison.csv.

    Returns {window: [{kind, rank, arch, model_id, test_macro_auc_pr}]}.
    """
    out: dict[int, list[dict]] = {}
    if arch_df.empty or "window" not in arch_df.columns:
        return out
    for w, grp in arch_df.groupby("window"):
        sub = (grp.dropna(subset=["test_macro_auc_pr"])
                  .sort_values("test_macro_auc_pr", ascending=False)
                  .head(int(top_k)).reset_index(drop=True))
        rows = []
        for i, r in sub.iterrows():
            rows.append({
                "kind":     "sequence",
                "rank":     int(i + 1),
                "arch":     str(r.get("arch", "")),
                "window":   int(w),
                "model_id": str(r.get("model_id", "")),
                "test_macro_auc_pr": float(r.get("test_macro_auc_pr",
                                                   float("nan"))),
            })
        if rows:
            out[int(w)] = rows
    return out


# ----- inline self-tests -----------------------------------------------
def _selftest_pick_best() -> None:
    df = pd.DataFrame([
        {"rank": 1, "family": "RandomForest", "strategy": "feature_level",
         "modality": np.nan, "window": 15, "model_id": "rf_15",
         "test_macro_f1": 0.42},
        {"rank": 2, "family": "LogReg", "strategy": "feature_level",
         "modality": np.nan, "window": 15, "model_id": "lr_15",
         "test_macro_f1": 0.38},
        {"rank": 3, "family": "XGBoost", "strategy": "feature_level",
         "modality": np.nan, "window": 15, "model_id": "xgb_15",
         "test_macro_f1": float("nan")},
    ])
    top1 = pick_best(df, top_k=1)
    assert len(top1) == 1 and top1[0]["model_id"] == "rf_15", top1
    top2 = pick_best(df, top_k=2)
    assert len(top2) == 2 and [t["model_id"] for t in top2] == ["rf_15", "lr_15"], top2
    top10 = pick_best(df, top_k=10)
    # NaN test_macro_f1 row is dropped before ranking.
    assert len(top10) == 2, top10

    arch = pd.DataFrame([
        {"arch": "BiLSTM", "window": 15, "test_macro_auc_pr": 0.52,
         "model_id": "BiLSTM_15s"},
        {"arch": "GRU",    "window": 15, "test_macro_auc_pr": 0.49,
         "model_id": "GRU_15s"},
        {"arch": "GRU",    "window": 30, "test_macro_auc_pr": 0.61,
         "model_id": "GRU_30s"},
    ])
    by_w = pick_best_arch(arch, top_k=1)
    assert by_w[15][0]["model_id"] == "BiLSTM_15s", by_w
    assert by_w[30][0]["model_id"] == "GRU_30s", by_w
    print("pick_best self-tests OK")


_selftest_pick_best()
'''


# ───────────────────── 9. code-helpers-confidence ─────────────────────
CODE_HELPERS_CONFIDENCE = '''def top1_proba(p: np.ndarray) -> np.ndarray:
    """Per-row top-1 probability."""
    if p.size == 0:
        return np.empty(0)
    return np.asarray(p).max(axis=1)


def margin_top2(p: np.ndarray) -> np.ndarray:
    """Per-row (top-1 - top-2). 0 when only one column."""
    if p.size == 0:
        return np.empty(0)
    arr = np.asarray(p)
    sorted_p = np.sort(arr, axis=1)
    if arr.shape[1] < 2:
        return arr.max(axis=1)
    return sorted_p[:, -1] - sorted_p[:, -2]


def predictive_entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy of each row (in nats), with epsilon to avoid log(0)."""
    if p.size == 0:
        return np.empty(0)
    arr = np.clip(np.asarray(p), 1e-12, 1.0)
    return -(arr * np.log(arr)).sum(axis=1)


def confidence_summary(top1: np.ndarray, margin: np.ndarray,
                        entropy: np.ndarray) -> dict:
    """Dual-key summary of per-row confidence stats."""
    if top1.size == 0:
        return {
            "n":            _dual(0),
            "mean_top1":    _dual(float("nan")),
            "median_top1":  _dual(float("nan")),
            "mean_margin":  _dual(float("nan")),
            "median_margin": _dual(float("nan")),
            "mean_entropy": _dual(float("nan")),
            "p10_top1":     _dual(float("nan")),
            "p90_top1":     _dual(float("nan")),
            "frac_high_conf": _dual(float("nan")),
        }
    return {
        "n":             _dual(int(top1.size)),
        "mean_top1":     _dual(float(np.mean(top1))),
        "median_top1":   _dual(float(np.median(top1))),
        "mean_margin":   _dual(float(np.mean(margin))),
        "median_margin": _dual(float(np.median(margin))),
        "mean_entropy":  _dual(float(np.mean(entropy))),
        "p10_top1":      _dual(float(np.percentile(top1, 10))),
        "p90_top1":      _dual(float(np.percentile(top1, 90))),
        "frac_high_conf": _dual(float((top1 >= 0.8).mean())),
    }


# ----- inline self-tests -----------------------------------------------
def _selftest_confidence() -> None:
    p = np.array([
        [0.7, 0.2, 0.1],
        [0.4, 0.4, 0.2],
        [0.34, 0.33, 0.33],
    ])
    t1 = top1_proba(p)
    assert np.allclose(t1, [0.7, 0.4, 0.34]), t1
    m = margin_top2(p)
    assert np.allclose(m, [0.5, 0.0, 0.01]), m
    h = predictive_entropy(p)
    # max-entropy uniform 3-class is log(3) ≈ 1.0986
    assert h[2] > h[0], (h[2], h[0])
    summ = confidence_summary(t1, m, h)
    assert summ["n"]["machine"] == 3, summ
    assert 0.0 < summ["mean_top1"]["machine"] < 1.0, summ
    print("confidence self-tests OK")


_selftest_confidence()
'''


# ───────────────────── 10. code-helpers-calibration ────────────────────
CODE_HELPERS_CALIBRATION = '''def reliability_bins(top1: np.ndarray, correct: np.ndarray,
                       n_bins: int = N_RELIABILITY_BINS) -> pd.DataFrame:
    """Equal-width bins on [0, 1]. Per bin: count, mean predicted prob,
    empirical accuracy. Empty bins are dropped from the returned frame."""
    if top1.size == 0:
        return pd.DataFrame(columns=["bin_lo", "bin_hi", "n",
                                       "mean_pred_prob", "empirical_acc"])
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (top1 >= lo) & (top1 <= hi)
        else:
            mask = (top1 >= lo) & (top1 < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        rows.append({
            "bin_lo":         float(lo),
            "bin_hi":         float(hi),
            "n":              n,
            "mean_pred_prob": float(top1[mask].mean()),
            "empirical_acc":  float(correct[mask].mean()),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(top1: np.ndarray, correct: np.ndarray,
                                n_bins: int = N_RELIABILITY_BINS) -> dict:
    """Standard ECE: weighted mean |empirical_acc - mean_pred_prob| per bin.
    Also returns MCE (max bin gap), the reliability frame, and bin-mid
    overlay metadata for figures."""
    bins = reliability_bins(top1, correct, n_bins=n_bins)
    if bins.empty:
        return {"ece": float("nan"), "mce": float("nan"), "bins": bins,
                "n_bins_filled": 0}
    n_total = bins["n"].sum()
    gaps = (bins["empirical_acc"] - bins["mean_pred_prob"]).abs()
    ece = float((bins["n"] / n_total * gaps).sum())
    mce = float(gaps.max())
    return {"ece": ece, "mce": mce, "bins": bins,
            "n_bins_filled": int(len(bins))}


def brier_score_multiclass(y_true: np.ndarray, y_proba: np.ndarray,
                            classes: list[str], target_labels: list[str] | None = None
                            ) -> float:
    """Multi-class Brier: mean squared error between aligned proba matrix
    and one-hot encoded truth, summed across classes (== 0 when both
    perfect, == 2 worst case)."""
    target_labels = target_labels or EMOTION_LABELS
    if y_proba.size == 0 or len(y_true) == 0:
        return float("nan")
    cls = list(classes)
    aligned = np.zeros((len(y_true), len(target_labels)), dtype=float)
    for i, c in enumerate(target_labels):
        if c in cls:
            j = cls.index(c)
            aligned[:, i] = y_proba[:, j]
    one_hot = np.zeros_like(aligned)
    for i, t in enumerate(y_true):
        if t in target_labels:
            one_hot[i, target_labels.index(t)] = 1.0
    return float(np.mean(np.sum((aligned - one_hot) ** 2, axis=1)))


def negative_log_likelihood(y_true: np.ndarray, y_proba: np.ndarray,
                              classes: list[str],
                              target_labels: list[str] | None = None) -> float:
    target_labels = target_labels or EMOTION_LABELS
    if y_proba.size == 0 or len(y_true) == 0:
        return float("nan")
    cls = list(classes)
    aligned = np.zeros((len(y_true), len(target_labels)), dtype=float)
    for i, c in enumerate(target_labels):
        if c in cls:
            j = cls.index(c)
            aligned[:, i] = y_proba[:, j]
    aligned = np.clip(aligned, 1e-12, 1.0)
    nlls = []
    for i, t in enumerate(y_true):
        if t not in target_labels:
            continue
        nlls.append(-np.log(aligned[i, target_labels.index(t)]))
    return float(np.mean(nlls)) if nlls else float("nan")


def per_class_ece_multilabel(y_true: np.ndarray, y_proba: np.ndarray,
                               labels: list[str] | None = None,
                               n_bins: int = N_RELIABILITY_BINS) -> dict:
    """Per-emotion (one-vs-rest) ECE for the M8b multi-label case."""
    labels = labels or EMOTION_LABELS
    out = {}
    if y_true.size == 0 or y_proba.size == 0:
        return {lab: {"ece": float("nan"), "n": 0} for lab in labels}
    for j, lab in enumerate(labels):
        col_p = y_proba[:, j]
        col_t = y_true[:, j].astype(int)
        # Treat the binary problem as "what is the probability of the
        # positive class vs ECE" — top1 == max(p, 1-p), correct flag is
        # whether the predicted side matches truth.
        p_top1 = np.maximum(col_p, 1 - col_p)
        correct = ((col_p >= 0.5).astype(int) == col_t).astype(int)
        ece = expected_calibration_error(p_top1, correct, n_bins=n_bins)
        out[lab] = {"ece": float(ece["ece"]), "mce": float(ece["mce"]),
                    "n":   int(col_t.size),
                    "n_bins_filled": int(ece["n_bins_filled"])}
    return out


def brier_score_multilabel(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    if y_true.size == 0 or y_proba.size == 0:
        return float("nan")
    return float(np.mean((y_proba - y_true.astype(float)) ** 2))


def negative_log_likelihood_multilabel(y_true: np.ndarray,
                                         y_proba: np.ndarray) -> float:
    if y_true.size == 0 or y_proba.size == 0:
        return float("nan")
    p = np.clip(y_proba, 1e-12, 1 - 1e-12)
    yt = y_true.astype(float)
    return float(-np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p)))


# ----- inline self-tests -----------------------------------------------
def _selftest_calibration() -> None:
    # Perfectly calibrated 3-class toy.
    rng = np.random.default_rng(42)
    n = 1000
    p = rng.dirichlet([1.0, 1.0, 1.0], size=n)
    classes = ["A", "B", "C"]
    # Sample y from p so empirical-acc per bin matches mean-prob.
    y_idx = np.array([rng.choice(3, p=row) for row in p])
    y_true = np.array([classes[i] for i in y_idx])
    y_pred = np.array([classes[i] for i in p.argmax(axis=1)])
    correct = (y_pred == y_true).astype(int)
    top1 = p.max(axis=1)
    cal = expected_calibration_error(top1, correct, n_bins=10)
    # Sampling-from-p is well-calibrated by construction; ECE should be small.
    assert cal["ece"] < 0.10, cal["ece"]

    brier = brier_score_multiclass(y_true, p, classes, classes)
    assert 0.0 <= brier <= 2.0, brier

    nll = negative_log_likelihood(y_true, p, classes, classes)
    assert nll > 0, nll

    # Multi-label.
    y_t_ml = (rng.random((n, 3)) < 0.3).astype(int)
    p_ml = rng.random((n, 3))
    pe_ece = per_class_ece_multilabel(y_t_ml, p_ml, labels=["a", "b", "c"], n_bins=10)
    assert set(pe_ece.keys()) == {"a", "b", "c"}, pe_ece.keys()
    assert all(0.0 <= v["ece"] <= 1.0 for v in pe_ece.values()), pe_ece
    print("calibration self-tests OK")


_selftest_calibration()
'''


# ───────────────────── 11. code-helpers-coverage ───────────────────────
CODE_HELPERS_COVERAGE = '''def risk_coverage_curve(top1: np.ndarray, correct: np.ndarray
                          ) -> pd.DataFrame:
    """Risk-coverage curve: sort rows by descending confidence, then sweep
    coverage from 1/N → 1.0. At each coverage k, accuracy = mean(correct
    over top-k rows), error = 1 - accuracy."""
    if top1.size == 0:
        return pd.DataFrame(columns=["coverage_pct", "abstention_threshold",
                                       "accuracy_at_coverage",
                                       "error_at_coverage"])
    n = top1.size
    order = np.argsort(-top1)        # high confidence first
    sorted_correct = correct[order]
    sorted_top1 = top1[order]
    cum_correct = np.cumsum(sorted_correct)
    coverage = np.arange(1, n + 1) / n
    accuracy = cum_correct / np.arange(1, n + 1)
    threshold = sorted_top1.copy()
    return pd.DataFrame({
        "coverage_pct":          coverage,
        "abstention_threshold":  threshold,
        "accuracy_at_coverage":  accuracy,
        "error_at_coverage":     1.0 - accuracy,
    })


def aurc(curve: pd.DataFrame) -> float:
    """Area under the risk-coverage curve. Lower = better (low risk per
    coverage). Trapezoid integration of (coverage, error)."""
    if curve.empty or len(curve) < 2:
        return float("nan")
    x = curve["coverage_pct"].to_numpy()
    y = curve["error_at_coverage"].to_numpy()
    return float(np.trapezoid(y, x))


def selective_accuracy_at(curve: pd.DataFrame, coverage_pct: float) -> float:
    """Linearly interpolate the accuracy_at_coverage at the requested
    coverage_pct. Returns NaN if the curve is empty."""
    if curve.empty:
        return float("nan")
    x = curve["coverage_pct"].to_numpy()
    y = curve["accuracy_at_coverage"].to_numpy()
    return float(np.interp(coverage_pct, x, y))


# ----- inline self-tests -----------------------------------------------
def _selftest_coverage() -> None:
    # 100 rows; first 50 perfectly confident & correct, next 50 noisy.
    rng = np.random.default_rng(0)
    top1 = np.concatenate([np.full(50, 0.95), rng.uniform(0.3, 0.6, 50)])
    correct = np.concatenate([np.ones(50, dtype=int),
                              (rng.random(50) < 0.5).astype(int)])
    curve = risk_coverage_curve(top1, correct)
    assert len(curve) == 100, curve
    # Low coverage (only most-confident rows kept) → accuracy = 1.0.
    assert curve["accuracy_at_coverage"].iloc[0] == 1.0, curve.head()
    # End-to-end: full-coverage accuracy strictly less than top-50 accuracy.
    acc_full = curve["accuracy_at_coverage"].iloc[-1]
    acc_top50 = curve["accuracy_at_coverage"].iloc[49]
    assert acc_full < acc_top50, (acc_full, acc_top50)
    a = aurc(curve)
    assert 0.0 <= a <= 1.0, a
    sa50 = selective_accuracy_at(curve, 0.5)
    assert sa50 >= 0.99, sa50    # the most-confident half is all correct
    print("coverage self-tests OK")


_selftest_coverage()
'''


# ───────────────────── 12. code-helpers-calibrator ─────────────────────
CODE_HELPERS_CALIBRATOR = '''try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.isotonic import IsotonicRegression
    _HAS_SKLEARN_CAL = True
except Exception:
    LogisticRegression = None         # type: ignore
    IsotonicRegression = None         # type: ignore
    _HAS_SKLEARN_CAL = False


def fit_platt(val_top1: np.ndarray, val_correct: np.ndarray) -> Any:
    """Fit a 1D logistic regression top1 -> P(correct). Used to rescale
    confidence scores. Returns None if sklearn unavailable or input is
    too small."""
    if not _HAS_SKLEARN_CAL or val_top1.size < 20:
        return None
    X = val_top1.reshape(-1, 1)
    y = val_correct.astype(int)
    if len(set(y)) < 2:
        return None      # degenerate: all correct or all wrong
    lr = LogisticRegression(max_iter=2000, random_state=DEFAULT_SEED)
    try:
        lr.fit(X, y)
    except Exception as ex:
        warnings.warn(f"Platt fit failed: {ex!r}", UserWarning)
        return None
    return lr


def fit_isotonic(val_top1: np.ndarray, val_correct: np.ndarray) -> Any:
    if not _HAS_SKLEARN_CAL or val_top1.size < 20:
        return None
    if len(set(val_correct.astype(int).tolist())) < 2:
        return None
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    try:
        iso.fit(val_top1, val_correct.astype(int))
    except Exception as ex:
        warnings.warn(f"Isotonic fit failed: {ex!r}", UserWarning)
        return None
    return iso


def apply_calibrator(calibrator: Any, top1: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return top1
    try:
        if hasattr(calibrator, "predict_proba"):
            return calibrator.predict_proba(top1.reshape(-1, 1))[:, 1]
        return np.asarray(calibrator.predict(top1))
    except Exception as ex:
        warnings.warn(f"Calibrator apply failed: {ex!r}", UserWarning)
        return top1


# ----- inline self-tests -----------------------------------------------
def _selftest_calibrator() -> None:
    rng = np.random.default_rng(0)
    n = 500
    # Construct over-confident top1: model says 0.9, truth is 0.6.
    top1 = rng.uniform(0.5, 0.99, n)
    correct = (rng.random(n) < (top1 * 0.7)).astype(int)
    pl = fit_platt(top1, correct)
    if pl is not None:    # sklearn available
        rescaled = apply_calibrator(pl, top1)
        assert rescaled.size == top1.size, rescaled.shape
        # Platt should pull confidences down on average.
        assert rescaled.mean() <= top1.mean() + 1e-3, (rescaled.mean(), top1.mean())
    iso = fit_isotonic(top1, correct)
    if iso is not None:
        rescaled = apply_calibrator(iso, top1)
        assert (rescaled >= 0).all() and (rescaled <= 1).all(), (rescaled.min(), rescaled.max())
    print("calibrator self-tests OK")


_selftest_calibrator()
'''


# ───────────────────── 13. code-helpers-fairness ───────────────────────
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


def confidence_per_slice(predictions_df: pd.DataFrame,
                          field: str,
                          *, top1_col: str = "top1_proba",
                          correct_col: str = "_correct") -> pd.DataFrame:
    """Per-slice mean top-1 + per-slice ECE. predictions_df must already
    carry a `_correct` column (1/0) and the demographic field column."""
    if predictions_df.empty or field not in predictions_df.columns:
        return pd.DataFrame(columns=["slice", "n", "mean_top1", "ece"])
    rows = []
    for level, grp in predictions_df.groupby(field):
        n = len(grp)
        if n == 0:
            continue
        t1 = grp[top1_col].to_numpy(dtype=float)
        c  = grp[correct_col].to_numpy(dtype=int)
        ece_block = expected_calibration_error(t1, c, n_bins=N_RELIABILITY_BINS)
        rows.append({
            "slice":     str(level),
            "n":         int(n),
            "mean_top1": float(np.mean(t1)),
            "ece":       float(ece_block["ece"]) if ece_block["ece"] == ece_block["ece"]
                          else float("nan"),
        })
    return pd.DataFrame(rows).sort_values("slice").reset_index(drop=True)
'''


# ───────────────────── 14. code-helpers-recommend ──────────────────────
CODE_HELPERS_RECOMMEND = '''def recommend_calibration(*, ece: float, mce: float,
                            high_bin_acc: float | None,
                            high_bin_mid: float | None,
                            low_bin_acc: float | None,
                            low_bin_mid: float | None,
                            disparate_demographic_ece: float | None
                            ) -> dict:
    """Map calibration diagnostics to {method, reason, diagnosis}.

    Order matters:
      disparate_per_demographic > over_confident > severely_miscalibrated >
      mildly_miscalibrated > under_confident > well_calibrated.
    """
    if (disparate_demographic_ece is not None
            and disparate_demographic_ece == disparate_demographic_ece
            and disparate_demographic_ece > TH_DISPARATE_ECE):
        return {
            "diagnosis": "disparate_per_demographic",
            "method":    "per_slice_platt",
            "reason":    (f"max-min ECE across demographic slices = "
                          f"{disparate_demographic_ece:.3f} > {TH_DISPARATE_ECE} "
                          "— a single calibrator hides slice-level miscalibration."),
        }
    if (high_bin_acc is not None and high_bin_mid is not None
            and high_bin_acc == high_bin_acc
            and high_bin_acc < high_bin_mid - TH_OVER_CONFIDENCE):
        return {
            "diagnosis": "over_confident",
            "method":    "temperature",
            "reason":    (f"high-confidence bin empirical accuracy "
                          f"{high_bin_acc:.3f} ≪ bin mid {high_bin_mid:.3f}; "
                          "softening logits via T > 1 fixes systematic over-confidence."),
        }
    if ece != ece:        # NaN ECE (no test rows)
        return {
            "diagnosis": "unknown",
            "method":    "none",
            "reason":    "ECE undefined — insufficient test rows for a reliability fit.",
        }
    if ece >= TH_MILDLY_MISCAL:
        return {
            "diagnosis": "severely_miscalibrated",
            "method":    "isotonic",
            "reason":    (f"ECE = {ece:.3f} ≥ {TH_MILDLY_MISCAL}; "
                          "non-parametric isotonic regression fits non-monotone "
                          "reliability curves."),
        }
    if ece >= TH_WELL_CALIBRATED:
        return {
            "diagnosis": "mildly_miscalibrated",
            "method":    "platt",
            "reason":    (f"ECE = {ece:.3f} in [{TH_WELL_CALIBRATED}, "
                          f"{TH_MILDLY_MISCAL}); single-parameter sigmoid "
                          "is the safe rescaling for monotone bias."),
        }
    if (low_bin_acc is not None and low_bin_mid is not None
            and low_bin_acc == low_bin_acc
            and low_bin_acc > low_bin_mid + TH_OVER_CONFIDENCE):
        return {
            "diagnosis": "under_confident",
            "method":    "none",
            "reason":    (f"low-confidence bin empirical accuracy "
                          f"{low_bin_acc:.3f} ≫ bin mid {low_bin_mid:.3f}; "
                          "recalibration would make the accept-rate too "
                          "aggressive — leave alone."),
        }
    return {
        "diagnosis": "well_calibrated",
        "method":    "none",
        "reason":    (f"ECE = {ece:.3f} < {TH_WELL_CALIBRATED}; "
                      "probabilities already match empirical frequencies."),
    }


def cross_cutting_calibration_hints(*, aurc_value: float | None,
                                      bimodal_margin_frac: float | None,
                                      majority_class_frac: float | None
                                      ) -> list[dict]:
    """Cross-cutting advice emitted alongside the primary recommendation."""
    hints: list[dict] = []
    if (aurc_value is not None and aurc_value == aurc_value
            and aurc_value > TH_AURC_USEFUL):
        hints.append({"signal": "useful_confidence_ordering",
                       "advice": ("AURC > 0.10 — the model has useful "
                                   "confidence ordering. Recommend an abstention "
                                   "threshold at coverage where selective_accuracy "
                                   "first crosses 0.95.")})
    if (bimodal_margin_frac is not None
            and bimodal_margin_frac == bimodal_margin_frac
            and bimodal_margin_frac > 0.15):
        hints.append({"signal": "bimodal_margin",
                       "advice": (f"{bimodal_margin_frac:.0%} of rows have "
                                   "top1 ≈ top2; the model is genuinely uncertain. "
                                   "Consider a 'multi-emotion' label or sequence-context fusion.")})
    if (majority_class_frac is not None
            and majority_class_frac == majority_class_frac
            and majority_class_frac >= 0.60):
        hints.append({"signal": "predictions_dominated_by_one_class",
                       "advice": (f"one class accounts for "
                                   f"{majority_class_frac:.0%} of predictions; "
                                   "miscalibration may be class-imbalance leakage "
                                   "— revisit M8a SMOTE strategy.")})
    return hints


# ----- inline self-tests -----------------------------------------------
def _selftest_recommend() -> None:
    r = recommend_calibration(ece=0.02, mce=0.05, high_bin_acc=None,
                                high_bin_mid=None, low_bin_acc=None,
                                low_bin_mid=None,
                                disparate_demographic_ece=None)
    assert r["diagnosis"] == "well_calibrated", r

    r = recommend_calibration(ece=0.07, mce=0.10, high_bin_acc=None,
                                high_bin_mid=None, low_bin_acc=None,
                                low_bin_mid=None,
                                disparate_demographic_ece=None)
    assert r["diagnosis"] == "mildly_miscalibrated" and r["method"] == "platt", r

    r = recommend_calibration(ece=0.20, mce=0.30, high_bin_acc=None,
                                high_bin_mid=None, low_bin_acc=None,
                                low_bin_mid=None,
                                disparate_demographic_ece=None)
    assert r["diagnosis"] == "severely_miscalibrated" and r["method"] == "isotonic", r

    r = recommend_calibration(ece=0.05, mce=0.10,
                                high_bin_acc=0.50, high_bin_mid=0.90,
                                low_bin_acc=None, low_bin_mid=None,
                                disparate_demographic_ece=None)
    assert r["diagnosis"] == "over_confident" and r["method"] == "temperature", r

    r = recommend_calibration(ece=0.03, mce=0.05, high_bin_acc=None,
                                high_bin_mid=None, low_bin_acc=None,
                                low_bin_mid=None,
                                disparate_demographic_ece=0.08)
    assert r["diagnosis"] == "disparate_per_demographic", r

    hints = cross_cutting_calibration_hints(aurc_value=0.20,
                                              bimodal_margin_frac=0.20,
                                              majority_class_frac=0.70)
    assert len(hints) == 3, hints
    print("recommend self-tests OK")


_selftest_recommend()
'''


# ───────────────────── 15. code-helpers-viz ────────────────────────────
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


def fig_reliability(bins_df: pd.DataFrame, title: str):
    if not _HAS_PLOTLY or bins_df.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                              name="perfect calibration",
                              line=dict(color="grey", dash="dash")))
    fig.add_trace(go.Scatter(x=bins_df["mean_pred_prob"],
                              y=bins_df["empirical_acc"],
                              mode="lines+markers",
                              marker=dict(size=8, color="#E63946"),
                              name="empirical",
                              text=[f"n={n}" for n in bins_df["n"]]))
    fig.update_layout(title=title, xaxis_title="mean predicted prob (bin)",
                       yaxis_title="empirical accuracy (bin)",
                       xaxis_range=[0, 1], yaxis_range=[0, 1],
                       margin=dict(t=40, l=60, r=20, b=40), height=400)
    return fig


def fig_confidence_hist(top1: np.ndarray, correct: np.ndarray, title: str):
    if not _HAS_PLOTLY or top1.size == 0:
        return None
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=top1[correct == 1], name="correct",
                                marker_color="#2a9d8f", opacity=0.65,
                                nbinsx=20))
    fig.add_trace(go.Histogram(x=top1[correct == 0], name="wrong",
                                marker_color="#e63946", opacity=0.65,
                                nbinsx=20))
    fig.update_layout(title=title, xaxis_title="top-1 probability",
                       yaxis_title="count", barmode="overlay",
                       margin=dict(t=40, l=60, r=20, b=40), height=380)
    return fig


def fig_margin_dist(margin: np.ndarray, title: str):
    if not _HAS_PLOTLY or margin.size == 0:
        return None
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=margin, marker_color="#457B9D", nbinsx=30))
    fig.update_layout(title=title,
                       xaxis_title="margin (top1 - top2)",
                       yaxis_title="count",
                       margin=dict(t=40, l=60, r=20, b=40), height=380)
    return fig


def fig_risk_coverage(curve: pd.DataFrame, title: str):
    if not _HAS_PLOTLY or curve.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=curve["coverage_pct"],
                              y=curve["accuracy_at_coverage"],
                              mode="lines", name="selective accuracy",
                              line=dict(color="#6A994E")))
    fig.add_trace(go.Scatter(x=curve["coverage_pct"],
                              y=curve["error_at_coverage"],
                              mode="lines", name="risk",
                              line=dict(color="#E63946", dash="dot")))
    fig.update_layout(title=title, xaxis_title="coverage",
                       yaxis_title="accuracy / error",
                       xaxis_range=[0, 1], yaxis_range=[0, 1.0],
                       margin=dict(t=40, l=60, r=20, b=40), height=380)
    return fig


def fig_per_class_confidence(per_class_df: pd.DataFrame, title: str):
    if not _HAS_PLOTLY or per_class_df.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Bar(x=per_class_df["emotion"],
                          y=per_class_df["mean_top1"],
                          marker_color="#48CAE4",
                          name="mean top-1",
                          text=[f"{v:.2f}" for v in per_class_df["mean_top1"]],
                          textposition="outside"))
    fig.update_layout(title=title, yaxis_title="mean top-1 prob",
                       margin=dict(t=40, l=60, r=20, b=80), height=380,
                       yaxis_range=[0, 1])
    return fig


def fig_per_demographic_confidence(slices_df: pd.DataFrame, field: str,
                                     title: str):
    if not _HAS_PLOTLY or slices_df.empty:
        return None
    fig = go.Figure()
    fig.add_trace(go.Bar(x=slices_df["slice"], y=slices_df["mean_top1"],
                          marker_color="#9D8189", name="mean top-1",
                          text=[f"{v:.2f}" for v in slices_df["mean_top1"]],
                          textposition="outside"))
    fig.add_trace(go.Scatter(x=slices_df["slice"], y=slices_df["ece"],
                              mode="lines+markers", name="ECE",
                              yaxis="y2",
                              line=dict(color="#E63946")))
    fig.update_layout(title=title, xaxis_title=field,
                       yaxis=dict(title="mean top-1", range=[0, 1]),
                       yaxis2=dict(title="ECE", overlaying="y", side="right",
                                    range=[0, 0.5]),
                       margin=dict(t=40, l=60, r=60, b=80), height=380)
    return fig
'''


# ───────────────────── 16. code-helpers-report ─────────────────────────
CODE_HELPERS_REPORT = '''try:
    from jinja2 import Template
    _HAS_JINJA = True
except Exception:
    Template = None
    _HAS_JINJA = False


_REPORT_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>M9b Confidence · {{ run_id }} · {{ m9b_id }}</title>
<style>
  body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;color:#333;background:#fff;}
  h1{font-size:22px;color:#1a1a2e;}
  h2{font-size:18px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:6px;}
  h3{font-size:15px;margin-top:18px;color:#2a2a4a;}
  table{border-collapse:collapse;margin:8px 0;font-size:13px;}
  th,td{border:1px solid #ddd;padding:4px 8px;text-align:left;}
  th{background:#f6f6f6;}
  .summary{background:#f9f9fc;padding:12px;border-radius:8px;margin:16px 0;}
  .diag-well_calibrated{color:#2a9d8f;}
  .diag-mildly_miscalibrated{color:#e9c46a;}
  .diag-severely_miscalibrated{color:#c1121f;}
  .diag-over_confident{color:#9d4edd;}
  .diag-under_confident{color:#003566;}
  .diag-disparate_per_demographic{color:#9d0208;}
  .badge{display:inline-block;padding:2px 8px;border-radius:12px;background:#eee;font-size:11px;}
  .recipe{font-family:monospace;}
</style></head><body>
<h1>M9b Confidence · {{ run_id }} · {{ m9b_id }}</h1>

<div class="summary">
  <p><b>Source run:</b> {{ run_id }}<br/>
     <b>M9 id:</b> {{ m9_id }} &nbsp;
     <b>M8a id:</b> {{ m8a_id }} &nbsp; <b>M8b id:</b> {{ m8b_id }}<br/>
     <b>Top-K:</b> {{ top_k }} &nbsp;
     <b>Fit calibrator:</b> {{ fit_calibrator }} &nbsp;
     <b>Demographics audit:</b> {{ demographics_audit }}<br/>
     <b>Best models audited:</b> {{ n_best_models }}<br/>
     <b>Created:</b> {{ created_at }} &nbsp; <b>Elapsed:</b> {{ elapsed_s }}s
  </p>
</div>

<h2>1 · Summary</h2>
<p>{{ summary_text|safe }}</p>

<h2>2 · Best models</h2>
{{ best_models_table|safe }}

<h2>3 · Per-row confidence stats</h2>
{{ confidence_html|safe }}

<h2>4 · Calibration audit</h2>
{{ calibration_html|safe }}

<h2>5 · Selective prediction (risk-coverage)</h2>
{{ coverage_html|safe }}

<h2>6 · Per-class confidence</h2>
{{ per_class_html|safe }}

<h2>7 · Per-demographic confidence</h2>
{% if demographic_html %}
  {{ demographic_html|safe }}
{% else %}
  <p><em>Demographic audit disabled or no demographic data on disk.</em></p>
{% endif %}

<h2>8 · Calibration recommendations</h2>
{{ recommendations_html|safe }}

<h3>Cross-cutting hints</h3>
<ul>
{% for h in cross_hints %}
  <li><b>{{ h.signal }}</b>: {{ h.advice }}</li>
{% endfor %}
{% if not cross_hints %}<li><em>(none)</em></li>{% endif %}
</ul>

<h2>QC</h2>
<pre>{{ qc_text }}</pre>
</body></html>
"""


def render_m9b_report(**ctx) -> str:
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


def render_recommendations_section(payloads: list[dict]) -> str:
    if not payloads:
        return "<p><em>(no recommendations)</em></p>"
    by_diag: dict[str, list[dict]] = {}
    for p in payloads:
        by_diag.setdefault(p.get("diagnosis", "unknown"), []).append(p)
    parts: list[str] = []
    order = ("disparate_per_demographic", "over_confident",
             "severely_miscalibrated", "mildly_miscalibrated",
             "under_confident", "well_calibrated", "unknown")
    for diag in order:
        members = by_diag.get(diag, [])
        if not members:
            continue
        rows_html = []
        for m in members:
            post_ece = m.get("post_ece")
            delta = m.get("delta_ece")
            extra = ""
            if post_ece is not None:
                extra = (f" · post-ECE = {post_ece:.3f}" if post_ece == post_ece
                         else "")
            if delta is not None and delta == delta:
                extra += f" (Δ={delta:+.3f})"
            rows_html.append(
                f"<tr><td>{m.get('model_id', '?')}</td>"
                f"<td>{m.get('window', '?')}s</td>"
                f"<td>{m.get('kind', '?')}</td>"
                f"<td><span class='recipe'>{m.get('method', '?')}</span></td>"
                f"<td>pre-ECE = {m.get('pre_ece', float('nan')):.3f}{extra}</td>"
                f"<td>{m.get('reason', '')}</td></tr>"
            )
        parts.append(
            f"<h3 class='diag-{diag}'>{diag.replace('_', ' ').title()} "
            f"({len(members)} model{'s' if len(members)!=1 else ''})</h3>"
            "<table><tr><th>model_id</th><th>window</th><th>kind</th>"
            "<th>method</th><th>diagnostics</th><th>reason</th></tr>"
            + "".join(rows_html) + "</table>")
    return "\\n".join(parts)
'''


# ─────────────────────────── 17. md-menu ───────────────────────────────
MD_MENU = """## Pick a run + M9 evaluation id, then click **Run M9b**

The Run button drills into the rank=1 model per (window × kind) on the M9 ranking files and writes the entire `confidence/M9B-*/` folder atomically. Skip is a no-op (sets `M9B_SKIPPED = True`).

`M9B_TOP_K` (default 1) controls how many models per (window × kind) the audit covers. Set to 3 to compare the top-3 calibration profiles side-by-side.

`M9B_FIT_CALIBRATOR` (default False) controls whether Platt / isotonic calibrators are actually *fit* on the val partition and rescored on test (in addition to the rule-based recommendation).
"""


# ─────────────────────────── 18. code-menu ─────────────────────────────
CODE_MENU = '''M9B_MODE: Any = None
M9B_RUN_ID: str | None = None
M9B_M9_ID: str | None = None
M9B_TOP_K: int = 1
M9B_FIT_CALIBRATOR: bool = False
M9B_DEMOGRAPHICS_AUDIT: bool = True
M9B_PIPELINE_REPLAY: bool = True
M9B_THIN_FIXTURE_OK: bool = False
M9B_SEED: int = DEFAULT_SEED


def _runs_with_m9() -> list[Path]:
    if not RUNS_ROOT.exists():
        return []
    out = []
    for r in sorted(RUNS_ROOT.glob("RUN-*")):
        if (r / "eval").exists() and any((r / "eval").glob("M9-*")):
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
    runs = _runs_with_m9()
    if not runs:
        display(HTML("<p><em>no runs with M9-* eval directories found.</em></p>"))
        return
    run_dd = W.Dropdown(options=[r.name for r in runs],
                         value=runs[-1].name, description="Run:")
    m9_dd = W.Dropdown(options=[], description="M9:")
    top_k = W.IntSlider(value=1, min=1, max=3, step=1, description="Top-K:")
    fit = W.Checkbox(value=False, description="fit calibrator")
    fair = W.Checkbox(value=True, description="demographic audit")
    btn_run = W.Button(description="Run M9b", button_style="success")
    btn_skip = W.Button(description="Skip", button_style="warning")
    out = W.Output()

    def _refresh_ids(*_):
        rp = RUNS_ROOT / run_dd.value
        m9_dd.options = [p.name for p in sorted((rp / "eval").glob("M9-*"))]
        if m9_dd.options:
            m9_dd.value = m9_dd.options[-1]

    run_dd.observe(_refresh_ids, names="value")
    _refresh_ids()

    def _on_run(_b):
        global M9B_MODE, M9B_RUN_ID, M9B_M9_ID, M9B_TOP_K
        global M9B_FIT_CALIBRATOR, M9B_DEMOGRAPHICS_AUDIT
        M9B_MODE = "run"
        M9B_RUN_ID = run_dd.value
        M9B_M9_ID = m9_dd.value
        M9B_TOP_K = int(top_k.value)
        M9B_FIT_CALIBRATOR = bool(fit.value)
        M9B_DEMOGRAPHICS_AUDIT = bool(fair.value)
        with out:
            clear_output()
            print(f"Picked run: {M9B_RUN_ID}  (M9={M9B_M9_ID}, "
                  f"top_k={M9B_TOP_K}, fit_cal={M9B_FIT_CALIBRATOR})")

    def _on_skip(_b):
        global M9B_MODE
        M9B_MODE = "skip"
        with out:
            clear_output()
            print("M9b skipped.")

    btn_run.on_click(_on_run); btn_skip.on_click(_on_skip)
    display(W.VBox([run_dd, m9_dd,
                     W.HBox([top_k, fit, fair]),
                     W.HBox([btn_run, btn_skip]), out]))


_build_menu()
'''


# ─────────────────────── 19. code-menu-fallback ────────────────────────
CODE_MENU_FALLBACK = '''M9B_SKIPPED = False
if globals().get("M9B_MODE") in (None, "skip"):
    runs = _runs_with_m9()
    eligible_run = None
    for rp in reversed(runs):
        m9_cands = sorted((rp / "eval").glob("M9-*"))
        if not m9_cands:
            continue
        # Need an M9 manifest pointing at M8a + M8b artefacts on disk.
        try:
            m9_man = json.loads((m9_cands[-1] / "manifest.json").read_text())
        except Exception:
            continue
        m8a_id = m9_man.get("m8a_id")
        m8b_id = m9_man.get("m8b_id")
        if not m8a_id or not (rp / "models" / m8a_id).exists():
            continue
        # M8b is optional but recommended — if no M8b artefact exists we'll
        # still audit M8a winners.
        eligible_run = rp
        break
    if eligible_run is None:
        M9B_SKIPPED = True
        print("(headless fallback) no runs with M9-* + M8 artefacts: "
              "M9B_SKIPPED=True")
    else:
        rp = eligible_run
        m9_cands = sorted((rp / "eval").glob("M9-*"))
        M9B_RUN_ID = rp.name
        M9B_M9_ID = m9_cands[-1].name
        M9B_MODE = "run"
        print(f"(headless fallback) M9b RUN_ID={M9B_RUN_ID} M9={M9B_M9_ID}")
elif M9B_MODE == "skip":
    M9B_SKIPPED = True
'''


# ─────────────────────────── 20. code-load ─────────────────────────────
CODE_LOAD = '''_run_folder = None
_m9_pack: dict | None = None
_m9_manifest: dict = {}
_m8a_pack = None
_m8b_pack = None
_split_users: dict[str, list[str]] = {"train": [], "val": [], "test": []}
_participants_df = pd.DataFrame()

if M9B_SKIPPED:
    print("(code-load skipped.)")
else:
    _run_folder = RUNS_ROOT / M9B_RUN_ID  # type: ignore[arg-type]
    if not _run_folder.exists():
        warnings.warn(f"run folder missing: {_run_folder}", UserWarning)
        M9B_SKIPPED = True
    else:
        _m9_manifest = load_m9_manifest(_run_folder, M9B_M9_ID)
        _m9_pack = load_m9_rankings(_run_folder, M9B_M9_ID)
        if not _m9_pack["rankings"] and _m9_pack["arch"].empty:
            warnings.warn(f"M9 dir {M9B_M9_ID} has empty comparison/", UserWarning)
            M9B_SKIPPED = True
        else:
            m8a_id = _m9_manifest.get("m8a_id")
            m8b_id = _m9_manifest.get("m8b_id")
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
            n_a = len(_m8a_pack["models"]) if _m8a_pack else 0
            n_b = len(_m8b_pack["models"]) if _m8b_pack else 0
            print(f"loaded: {len(_m9_pack['rankings'])} ranking windows, "
                  f"arch_df={len(_m9_pack['arch'])} rows, "
                  f"M8a={n_a} models, M8b={n_b} models, "
                  f"test_users={len(_split_users['test'])}, "
                  f"val_users={len(_split_users['val'])}")
'''


# ─────────────────── 21. code-features-and-inference ───────────────────
CODE_FEATURES_INFERENCE = '''_best_classifiers_per_window: dict[int, list[dict]] = {}
_best_seq_per_window: dict[int, list[dict]] = {}
_predictions_test: dict[str, dict] = {}    # key = "<model_id>__<W>s"
_predictions_val: dict[str, dict] = {}     # only populated when fit_cal=True
_test_features_per_window: dict[int, dict] = {}
_val_features_per_window: dict[int, dict] = {}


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


if M9B_SKIPPED or _m9_pack is None:
    print("(code-features-and-inference skipped.)")
else:
    # 1) Pick best models per window per kind.
    for w, df in _m9_pack["rankings"].items():
        _best_classifiers_per_window[w] = pick_best(df, top_k=M9B_TOP_K)
    _best_seq_per_window = pick_best_arch(_m9_pack["arch"], top_k=M9B_TOP_K)
    print(f"best models picked: classifier-windows={list(_best_classifiers_per_window.keys())}, "
          f"sequence-windows={list(_best_seq_per_window.keys())}")

    # 2) Build feature bundles for the partitions we'll consume.
    test_users = _split_users.get("test", [])
    val_users  = _split_users.get("val", [])
    fall_back = (not test_users) and M9B_THIN_FIXTURE_OK
    if fall_back:
        test_users = [p.name for p in _run_folder.iterdir()
                       if p.is_dir() and p.name.startswith("user_")]
        warnings.warn("M9B_THIN_FIXTURE_OK + no SPLIT test users: scoring on "
                      "all rows regardless of partition.", UserWarning)
    partition_filter = None if fall_back else "test"

    windows_needed = sorted(set(_best_classifiers_per_window.keys())
                             | set(_best_seq_per_window.keys()))
    for w in windows_needed:
        bundle = assemble_features(_run_folder, test_users,
                                     replay=M9B_PIPELINE_REPLAY,
                                     window_s=w,
                                     partition_filter=partition_filter)
        _test_features_per_window[w] = bundle
        if M9B_FIT_CALIBRATOR and val_users:
            val_bundle = assemble_features(_run_folder, val_users,
                                             replay=False,
                                             window_s=w,
                                             partition_filter="val")
            _val_features_per_window[w] = val_bundle
        print(f"  W={w}s: feature_level rows={len(bundle['feature_level'])}, "
              f"DLF mods={list(bundle['decision_level'].keys())}, "
              f"sequences={bundle['sequences']['X'].shape}")

    # 3) Re-run inference for every selected best model on test (and val
    # when fit_cal=True). Persist the predictions DataFrame keyed by
    # <model_id>__<window>.
    def _predict_classifier(pack: dict, best: dict, bundle: dict
                              ) -> pd.DataFrame:
        family   = best["family"]
        strategy = best["strategy"]
        modality = best.get("modality")
        window   = best["window"]
        m = _resolve_classifier(pack, family, strategy, modality, window)
        if m is None:
            warnings.warn(f"best classifier {best['model_id']} not on disk",
                          UserWarning)
            return pd.DataFrame()

        flf_df: pd.DataFrame = bundle.get("feature_level", pd.DataFrame())
        dlf_dict = bundle.get("decision_level", {})
        if strategy == "feature_level":
            if flf_df.empty:
                return pd.DataFrame()
            X, y_true = xy_split(flf_df)
            try:
                _ = assert_pipeline_inputs_match(m["model"], X, m["model_id"])
            except RuntimeError as ex:
                warnings.warn(str(ex), UserWarning)
                return pd.DataFrame()
            try:
                y_pred, y_proba, classes = infer_flf(m["model"], X)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: inference failed ({ex!r})",
                              UserWarning)
                return pd.DataFrame()
            return build_m8a_predictions_df(
                uid=flf_df.get("uid", pd.Series(["?"] * len(flf_df))).astype(str).tolist(),
                t_start=flf_df.get("t_start", pd.Series([None] * len(flf_df))).tolist(),
                t_end=flf_df.get("t_end", pd.Series([None] * len(flf_df))).tolist(),
                partition=flf_df.get("partition",
                            pd.Series(["?"] * len(flf_df))).astype(str).tolist(),
                y_true=y_true.tolist(),
                y_pred=y_pred.tolist(),
                y_proba=y_proba,
                classes=classes,
                target_label=flf_df.get("target_label", y_true).astype(str).tolist(),
            )
        elif strategy == "decision_level":
            per_mod = m["model"]["per_modality"]
            X_by_mod = {}; y_true = None; aux_df = None
            for mod, dfm in dlf_dict.items():
                if mod not in per_mod or dfm.empty:
                    continue
                Xi, yi = xy_split(dfm)
                X_by_mod[mod] = Xi
                if y_true is None:
                    y_true = yi
                    aux_df = dfm
            if not X_by_mod or y_true is None:
                return pd.DataFrame()
            try:
                y_pred, y_proba, classes = infer_dlf(per_mod, m["model"]["combiner"],
                                                       X_by_mod)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: DLF failed ({ex!r})",
                              UserWarning)
                return pd.DataFrame()
            return build_m8a_predictions_df(
                uid=aux_df.get("uid", pd.Series(["?"] * len(aux_df))).astype(str).tolist(),
                t_start=aux_df.get("t_start", pd.Series([None] * len(aux_df))).tolist(),
                t_end=aux_df.get("t_end", pd.Series([None] * len(aux_df))).tolist(),
                partition=aux_df.get("partition",
                            pd.Series(["?"] * len(aux_df))).astype(str).tolist(),
                y_true=y_true.tolist(),
                y_pred=y_pred.tolist(),
                y_proba=y_proba,
                classes=classes,
                target_label=aux_df.get("target_label", y_true).astype(str).tolist(),
            )
        else:
            return pd.DataFrame()

    def _predict_sequence(pack: dict, best: dict, bundle: dict
                            ) -> pd.DataFrame:
        arch   = best["arch"]
        window = best["window"]
        m = _resolve_sequence(pack, arch, window)
        if m is None:
            warnings.warn(f"best sequence {best['model_id']} not on disk",
                          UserWarning)
            return pd.DataFrame()
        seqs = bundle.get("sequences", {})
        X = seqs.get("X"); y = seqs.get("y_next1min")
        if X is None or y is None or X.size == 0:
            return pd.DataFrame()
        try:
            proba = infer_seq(m["model"], m["scaler_mean"], m["scaler_std"],
                               X.astype(np.float32))
        except Exception as ex:
            warnings.warn(f"{m['model_id']}: seq forward failed ({ex!r})",
                          UserWarning)
            return pd.DataFrame()
        return build_m8b_predictions_df(
            uid=seqs.get("uid"),
            t_anchor=seqs.get("t_anchor"),
            partition=seqs.get("partition"),
            y_true=np.asarray(y, dtype=np.int8),
            y_proba=proba,
        )

    # Apply to test partition.
    for w, bests in _best_classifiers_per_window.items():
        bundle = _test_features_per_window.get(w, {})
        for best in bests:
            df = _predict_classifier(_m8a_pack, best, bundle)
            if df.empty:
                continue
            key = f"{best['model_id']}"
            _predictions_test[key] = {"kind": "classifier",
                                        "best": best,
                                        "predictions": df}
    for w, bests in _best_seq_per_window.items():
        bundle = _test_features_per_window.get(w, {})
        for best in bests:
            df = _predict_sequence(_m8b_pack, best, bundle)
            if df.empty:
                continue
            key = f"{best['model_id']}"
            _predictions_test[key] = {"kind": "sequence",
                                        "best": best,
                                        "predictions": df}

    if M9B_FIT_CALIBRATOR:
        for w, bests in _best_classifiers_per_window.items():
            bundle = _val_features_per_window.get(w, {})
            if not bundle:
                continue
            for best in bests:
                df = _predict_classifier(_m8a_pack, best, bundle)
                if not df.empty:
                    _predictions_val[f"{best['model_id']}"] = {
                        "kind": "classifier", "best": best,
                        "predictions": df,
                    }
        for w, bests in _best_seq_per_window.items():
            bundle = _val_features_per_window.get(w, {})
            if not bundle:
                continue
            for best in bests:
                df = _predict_sequence(_m8b_pack, best, bundle)
                if not df.empty:
                    _predictions_val[f"{best['model_id']}"] = {
                        "kind": "sequence", "best": best,
                        "predictions": df,
                    }

    print(f"inference done: test={len(_predictions_test)} models, "
          f"val={len(_predictions_val)} models")
'''


# ─────────────────── 22. code-confidence-and-calibration ───────────────
CODE_CONFIDENCE_CALIBRATION = '''_confidence_summaries: dict[str, dict] = {}
_calibration_metrics: dict[str, dict] = {}     # per model: ece, mce, brier, nll, bins
_per_class_confidence: dict[str, pd.DataFrame] = {}

if M9B_SKIPPED:
    print("(code-confidence-and-calibration skipped.)")
else:
    for key, payload in _predictions_test.items():
        df = payload["predictions"]
        if df.empty:
            continue
        kind = payload["kind"]
        if kind == "classifier":
            top1 = df["top1_proba"].to_numpy(dtype=float)
            margin = df["margin"].to_numpy(dtype=float)
            entropy = df["entropy"].to_numpy(dtype=float)
            correct = (df["y_true"].astype(str)
                       == df["y_pred"].astype(str)).astype(int).to_numpy()
            df["_correct"] = correct       # used downstream by fairness slice
            summary = confidence_summary(top1, margin, entropy)
            _confidence_summaries[key] = summary

            cal = expected_calibration_error(top1, correct,
                                               n_bins=N_RELIABILITY_BINS)
            classes = EMOTION_LABELS
            y_proba_full = df[[f"p_{c}" for c in EMOTION_LABELS]].to_numpy(dtype=float)
            brier = brier_score_multiclass(df["y_true"].to_numpy(),
                                             y_proba_full, classes, EMOTION_LABELS)
            nll = negative_log_likelihood(df["y_true"].to_numpy(),
                                            y_proba_full, classes, EMOTION_LABELS)
            _calibration_metrics[key] = {
                "kind":        "classifier",
                "ece":         _dual(float(cal["ece"])),
                "mce":         _dual(float(cal["mce"])),
                "brier":       _dual(float(brier)),
                "nll":         _dual(float(nll)),
                "n_bins":      _dual(int(cal["n_bins_filled"])),
                "n":           _dual(int(len(df))),
                "bins":        cal["bins"],     # DataFrame, NOT in JSON
            }

            per_class_rows = []
            for emo in EMOTION_LABELS:
                mask = df["y_true"].astype(str) == emo
                n = int(mask.sum())
                if n == 0:
                    per_class_rows.append({"emotion": emo, "n": 0,
                                              "mean_top1": float("nan"),
                                              "std_top1": float("nan"),
                                              "frac_high_conf": float("nan"),
                                              "over_confident_flag": False})
                    continue
                t1 = top1[mask.to_numpy()]
                cor = correct[mask.to_numpy()]
                mean_t1 = float(t1.mean())
                hi = float((t1 >= 0.8).mean())
                # Over-confidence per-class proxy: mean top-1 - empirical accuracy.
                gap = mean_t1 - float(cor.mean())
                per_class_rows.append({
                    "emotion":            emo,
                    "n":                  n,
                    "mean_top1":          mean_t1,
                    "std_top1":           float(t1.std()),
                    "frac_high_conf":     hi,
                    "over_confident_flag": bool(gap > TH_OVER_CONFIDENCE),
                })
            _per_class_confidence[key] = pd.DataFrame(per_class_rows)
        else:    # sequence (multi-label)
            y_true_cols = [f"y_true_{c}" for c in EMOTION_LABELS]
            y_proba_cols = [f"y_proba_{c}" for c in EMOTION_LABELS]
            y_true = df[y_true_cols].to_numpy(dtype=int)
            y_proba = df[y_proba_cols].to_numpy(dtype=float)
            max_p = df["max_proba"].to_numpy(dtype=float)
            entropy = df["entropy"].to_numpy(dtype=float)
            margin = np.zeros_like(max_p)    # not meaningful for multi-label

            summary = confidence_summary(max_p, margin, entropy)
            _confidence_summaries[key] = summary

            per_class_ece = per_class_ece_multilabel(
                y_true, y_proba, labels=EMOTION_LABELS,
                n_bins=N_RELIABILITY_BINS)
            macro_ece = float(np.mean([v["ece"] for v in per_class_ece.values()
                                          if v["ece"] == v["ece"]])) \\
                         if per_class_ece else float("nan")
            macro_mce = float(np.mean([v["mce"] for v in per_class_ece.values()
                                          if v["mce"] == v["mce"]])) \\
                         if per_class_ece else float("nan")
            brier = brier_score_multilabel(y_true, y_proba)
            nll = negative_log_likelihood_multilabel(y_true, y_proba)
            # Build a flat reliability bin frame using max_p across emotions
            # (a coarse but useful overall picture).
            correct_max = (((y_proba >= 0.5).astype(int) == y_true).all(axis=1)
                           ).astype(int)
            df["_correct"] = correct_max
            cal_max = expected_calibration_error(max_p, correct_max,
                                                  n_bins=N_RELIABILITY_BINS)
            _calibration_metrics[key] = {
                "kind":         "sequence",
                "ece":          _dual(float(macro_ece)),
                "mce":          _dual(float(macro_mce)),
                "ece_max_p":    _dual(float(cal_max["ece"])),
                "brier":        _dual(float(brier)),
                "nll":          _dual(float(nll)),
                "n_bins":       _dual(int(cal_max["n_bins_filled"])),
                "n":            _dual(int(len(df))),
                "per_class_ece": {lab: {k2: float(v2)
                                          if isinstance(v2, float) else v2
                                          for k2, v2 in v.items()}
                                    for lab, v in per_class_ece.items()},
                "bins":         cal_max["bins"],
            }
            # Per-class confidence breakdown (per-emotion mean p, frac high conf).
            per_class_rows = []
            for j, emo in enumerate(EMOTION_LABELS):
                col_p = y_proba[:, j]; col_t = y_true[:, j]
                pred_pos = (col_p >= 0.5).astype(int)
                mean_p = float(col_p.mean())
                hi = float((col_p >= 0.8).mean())
                acc_pos = float((pred_pos == col_t).mean())
                per_class_rows.append({
                    "emotion": emo,
                    "n": int(len(col_p)),
                    "mean_top1": mean_p,
                    "std_top1": float(col_p.std()),
                    "frac_high_conf": hi,
                    "over_confident_flag":
                        bool(mean_p - acc_pos > TH_OVER_CONFIDENCE),
                })
            _per_class_confidence[key] = pd.DataFrame(per_class_rows)

    print(f"confidence + calibration computed for {len(_calibration_metrics)} models")
'''


# ─────────────────── 23. code-coverage ─────────────────────────────────
CODE_COVERAGE = '''_coverage_curves: dict[str, pd.DataFrame] = {}
_aurc_payloads: dict[str, dict] = {}

if M9B_SKIPPED:
    print("(code-coverage skipped.)")
else:
    for key, payload in _predictions_test.items():
        df = payload["predictions"]
        if df.empty or "_correct" not in df.columns:
            continue
        kind = payload["kind"]
        if kind == "classifier":
            top1 = df["top1_proba"].to_numpy(dtype=float)
        else:
            top1 = df["max_proba"].to_numpy(dtype=float)
        correct = df["_correct"].to_numpy(dtype=int)
        curve = risk_coverage_curve(top1, correct)
        _coverage_curves[key] = curve
        a = aurc(curve)
        sa = {f"selective_accuracy_{int(c*100)}":
                _dual(float(selective_accuracy_at(curve, c)))
              for c in COVERAGE_THRESHOLDS}
        _aurc_payloads[key] = {
            "kind":       kind,
            "aurc":       _dual(float(a)),
            "n":          _dual(int(len(df))),
            **sa,
        }
    print(f"coverage curves built for {len(_coverage_curves)} models")
'''


# ─────────────────── 24. code-fairness ─────────────────────────────────
CODE_FAIRNESS = '''_per_demographic_per_model: dict[str, dict[str, pd.DataFrame]] = {}
_demographic_summary: dict[str, dict] = {}

if M9B_SKIPPED or not M9B_DEMOGRAPHICS_AUDIT:
    print("(code-fairness skipped.)")
else:
    for key, payload in _predictions_test.items():
        df = payload["predictions"]
        if df.empty or "_correct" not in df.columns:
            continue
        joined = join_demographics(df, _participants_df)
        kind = payload["kind"]
        top1_col = "top1_proba" if kind == "classifier" else "max_proba"
        per_field: dict[str, pd.DataFrame] = {}
        per_field_summary: dict[str, dict] = {}
        for field in DEMOGRAPHIC_FIELDS:
            slices_df = confidence_per_slice(joined, field,
                                              top1_col=top1_col,
                                              correct_col="_correct")
            if slices_df.empty:
                continue
            per_field[field] = slices_df
            ece_vals = slices_df["ece"].dropna().to_numpy()
            mm = float(ece_vals.max() - ece_vals.min()) if ece_vals.size else float("nan")
            per_field_summary[field] = {
                "max_min_ece":          _dual(float(mm)),
                "n_slices":             _dual(int(len(slices_df))),
                "disparate_confidence":
                    _dual(bool(mm == mm and mm > TH_DISPARATE_ECE)),
            }
        _per_demographic_per_model[key] = per_field
        _demographic_summary[key] = per_field_summary
    print(f"demographic audit: {len(_per_demographic_per_model)} models")
'''


# ─────────────────── 25. code-recommendations ──────────────────────────
CODE_RECOMMENDATIONS = '''_recommendation_payloads: list[dict] = []
_fitted_calibrators: dict[str, Any] = {}

if M9B_SKIPPED:
    print("(code-recommendations skipped.)")
else:
    for key, payload in _predictions_test.items():
        df = payload["predictions"]
        cal = _calibration_metrics.get(key)
        if df.empty or cal is None:
            continue
        ece = float(cal["ece"]["machine"])
        mce = float(cal["mce"]["machine"])
        bins_df: pd.DataFrame = cal.get("bins")
        # High / low bin diagnostics.
        high_bin_acc = high_bin_mid = None
        low_bin_acc = low_bin_mid = None
        if isinstance(bins_df, pd.DataFrame) and not bins_df.empty:
            hi_rows = bins_df[bins_df["bin_lo"] >= 0.8]
            lo_rows = bins_df[bins_df["bin_hi"] <= 0.3]
            if not hi_rows.empty:
                w = hi_rows["n"].to_numpy(dtype=float)
                high_bin_acc = float((hi_rows["empirical_acc"]
                                       .to_numpy() * w).sum() / max(w.sum(), 1))
                high_bin_mid = float(((hi_rows["bin_lo"]
                                          + hi_rows["bin_hi"]).to_numpy() / 2
                                       * w).sum() / max(w.sum(), 1))
            if not lo_rows.empty:
                w = lo_rows["n"].to_numpy(dtype=float)
                low_bin_acc = float((lo_rows["empirical_acc"]
                                      .to_numpy() * w).sum() / max(w.sum(), 1))
                low_bin_mid = float(((lo_rows["bin_lo"]
                                         + lo_rows["bin_hi"]).to_numpy() / 2
                                      * w).sum() / max(w.sum(), 1))

        # Demographic disparity input.
        disp = None
        for f, summ in (_demographic_summary.get(key, {}) or {}).items():
            mm = (summ.get("max_min_ece") or {}).get("machine")
            if mm == mm and mm is not None:
                disp = max(disp, mm) if disp is not None else mm

        rec = recommend_calibration(ece=ece, mce=mce,
                                      high_bin_acc=high_bin_acc,
                                      high_bin_mid=high_bin_mid,
                                      low_bin_acc=low_bin_acc,
                                      low_bin_mid=low_bin_mid,
                                      disparate_demographic_ece=disp)

        # Cross-cutting hints.
        aurc_v = (_aurc_payloads.get(key, {}).get("aurc") or {}).get("machine")
        majority_frac = None
        if payload["kind"] == "classifier":
            counts = df["y_pred"].value_counts(normalize=True)
            majority_frac = float(counts.iloc[0]) if len(counts) else None
            margin = df["margin"].to_numpy(dtype=float)
            bimodal_frac = float((margin < 0.05).mean()) if margin.size else None
        else:
            bimodal_frac = None
        hints = cross_cutting_calibration_hints(
            aurc_value=aurc_v,
            bimodal_margin_frac=bimodal_frac,
            majority_class_frac=majority_frac)

        # Optionally fit Platt / isotonic on val and rescore test.
        post_ece = None; delta_ece = None
        if M9B_FIT_CALIBRATOR and rec["method"] in {"platt", "isotonic"}:
            val_pl = _predictions_val.get(key)
            if val_pl is not None:
                vdf = val_pl["predictions"]
                if not vdf.empty:
                    if payload["kind"] == "classifier":
                        v_t1 = vdf["top1_proba"].to_numpy(dtype=float)
                        v_correct = (vdf["y_true"].astype(str)
                                      == vdf["y_pred"].astype(str)) \\
                                       .astype(int).to_numpy()
                        t_top1 = df["top1_proba"].to_numpy(dtype=float)
                        t_correct = df["_correct"].to_numpy(dtype=int)
                    else:
                        v_t1 = vdf["max_proba"].to_numpy(dtype=float)
                        y_t = vdf[[f"y_true_{c}" for c in EMOTION_LABELS]] \\
                                  .to_numpy(dtype=int)
                        y_p = vdf[[f"y_proba_{c}" for c in EMOTION_LABELS]] \\
                                  .to_numpy(dtype=float)
                        v_correct = (((y_p >= 0.5).astype(int) == y_t).all(axis=1)
                                      ).astype(int)
                        t_top1 = df["max_proba"].to_numpy(dtype=float)
                        t_correct = df["_correct"].to_numpy(dtype=int)
                    if rec["method"] == "platt":
                        cal_obj = fit_platt(v_t1, v_correct)
                    else:
                        cal_obj = fit_isotonic(v_t1, v_correct)
                    if cal_obj is not None:
                        rescaled = apply_calibrator(cal_obj, t_top1)
                        new_cal = expected_calibration_error(rescaled,
                                                              t_correct,
                                                              n_bins=N_RELIABILITY_BINS)
                        post_ece = float(new_cal["ece"])
                        delta_ece = post_ece - ece
                        _fitted_calibrators[key] = cal_obj

        rec_full = {
            "model_id":  key,
            "kind":      payload["kind"],
            "window":    payload["best"]["window"],
            "diagnosis": rec["diagnosis"],
            "method":    rec["method"],
            "reason":    rec["reason"],
            "pre_ece":   ece,
            "pre_mce":   mce,
            "post_ece":  post_ece,
            "delta_ece": delta_ece,
            "hints":     hints,
        }
        _recommendation_payloads.append(rec_full)
    print(f"recommendations: {len(_recommendation_payloads)} models")
'''


# ─────────────────── 26. code-finalise ─────────────────────────────────
CODE_FINALISE = '''_m9b_save_report: dict | None = None


def run_m9b(run_folder: Path, m9_id: str, cfg: dict) -> dict:
    """Pure entry point. Atomic-writes everything under confidence/M9B-*/."""
    t0 = datetime.now(timezone.utc)
    cf_root = run_folder / "confidence"
    cf_root.mkdir(parents=True, exist_ok=True)
    m9b_id = _auto_m9b_id(cf_root)
    out_dir = cf_root / m9b_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) best_models.json.
    best_index: dict[str, dict] = {}
    for w, bests in _best_classifiers_per_window.items():
        best_index.setdefault(str(w), {})["classifier"] = [
            {k: v for k, v in b.items() if k != "test_macro_f1"}
            for b in bests
        ]
    for w, bests in _best_seq_per_window.items():
        best_index.setdefault(str(w), {})["sequence"] = [
            {k: v for k, v in b.items() if k != "test_macro_auc_pr"}
            for b in bests
        ]
    _atomic_write_json(out_dir / "best_models.json", best_index)

    # 2) Predictions parquets.
    pred_dir = out_dir / "predictions"
    for key, payload in _predictions_test.items():
        df = payload["predictions"].copy()
        df = df.drop(columns=["_correct"], errors="ignore")
        kind = payload["kind"]; w = payload["best"]["window"]
        if kind == "classifier":
            fname = (f"m8a_{payload['best']['family']}_"
                     f"{payload['best']['strategy']}_{w}s.parquet")
        else:
            fname = f"m8b_{payload['best']['arch']}_{w}s.parquet"
        _atomic_write_df(pred_dir / fname, df, fmt="parquet")

    # 3) Confidence summaries. (key already ends with `_{w}s` — don't repeat.)
    conf_dir = out_dir / "confidence"
    for key, summ in _confidence_summaries.items():
        _atomic_write_json(conf_dir / f"summary_{key}.json", summ)

    # 4) Calibration.
    cal_dir = out_dir / "calibration"
    for key, cal in _calibration_metrics.items():
        bins = cal.get("bins")
        # JSON: drop the bins DataFrame.
        cal_json = {k: v for k, v in cal.items() if k != "bins"}
        _atomic_write_json(cal_dir / f"metrics_{key}.json", cal_json)
        if isinstance(bins, pd.DataFrame) and not bins.empty:
            _atomic_write_df(cal_dir / f"reliability_{key}.csv", bins)

    # 5) Coverage.
    cov_dir = out_dir / "coverage"
    for key, curve in _coverage_curves.items():
        _atomic_write_df(cov_dir / f"risk_coverage_{key}.csv", curve)
    for key, payload in _aurc_payloads.items():
        _atomic_write_json(cov_dir / f"aurc_{key}.json", payload)

    # 6) Per-class confidence.
    pc_dir = out_dir / "per_class"
    for key, pc_df in _per_class_confidence.items():
        _atomic_write_df(pc_dir / f"confidence_{key}.csv", pc_df)

    # 7) Per-demographic confidence.
    if M9B_DEMOGRAPHICS_AUDIT:
        dem_dir = out_dir / "per_demographic"
        for key, fields in _per_demographic_per_model.items():
            for field, slices_df in fields.items():
                _atomic_write_df(
                    dem_dir / f"confidence_{field}__{key}.csv",
                    slices_df)
        _atomic_write_json(dem_dir / "summary.json", _demographic_summary)

    # 8) Recommendations.
    rec_dir = out_dir / "recommendations"
    for rec in _recommendation_payloads:
        _atomic_write_json(rec_dir / f"calibration_{rec['model_id']}.json", rec)
    summary_lines = [f"# M9b Calibration Recommendations",
                      f"_Run: {run_folder.name} · M9b: {m9b_id} · "
                      f"M9: {m9_id}_", ""]
    by_diag: dict[str, list[dict]] = {}
    for r in _recommendation_payloads:
        by_diag.setdefault(r["diagnosis"], []).append(r)
    order = ("disparate_per_demographic", "over_confident",
             "severely_miscalibrated", "mildly_miscalibrated",
             "under_confident", "well_calibrated", "unknown")
    for diag in order:
        members = by_diag.get(diag, [])
        if not members:
            continue
        summary_lines.append(f"## {diag.replace('_', ' ').title()} "
                              f"({len(members)} model(s))")
        for r in members:
            summary_lines.append(f"### {r['model_id']} · W={r['window']}s")
            summary_lines.append(f"- **Method:** `{r['method']}`")
            summary_lines.append(f"- pre-ECE = {r['pre_ece']:.3f}")
            if r.get("post_ece") is not None:
                summary_lines.append(f"- post-ECE = {r['post_ece']:.3f}"
                                       f" (Δ={r.get('delta_ece', 0):+.3f})")
            summary_lines.append(f"- Reason: {r['reason']}")
            for h in r.get("hints", []) or []:
                summary_lines.append(f"  - **{h['signal']}** — {h['advice']}")
            summary_lines.append("")
    _atomic_write_text(rec_dir / "summary.md", "\\n".join(summary_lines))

    # 9) Fitted calibrators (optional).
    if M9B_FIT_CALIBRATOR and _fitted_calibrators:
        fc_dir = out_dir / "fitted_calibrators"
        for key, cal_obj in _fitted_calibrators.items():
            try:
                fc_dir.mkdir(parents=True, exist_ok=True)
                joblib.dump(cal_obj, fc_dir / f"{key}.joblib")
            except Exception as ex:
                warnings.warn(f"failed to save calibrator for {key}: {ex!r}",
                              UserWarning)

    # 10) Figures.
    fig_dir = out_dir / "figures"
    confidence_html_blocks: list[str] = []
    calibration_html_blocks: list[str] = []
    coverage_html_blocks: list[str] = []
    per_class_html_blocks: list[str] = []
    demographic_html_blocks: list[str] = []
    for key, payload in _predictions_test.items():
        df = payload["predictions"]
        kind = payload["kind"]; w = payload["best"]["window"]
        title_suffix = f"{key} · W={w}s"
        if kind == "classifier":
            top1 = df["top1_proba"].to_numpy(dtype=float)
            margin = df["margin"].to_numpy(dtype=float)
            correct = df["_correct"].to_numpy(dtype=int)
        else:
            top1 = df["max_proba"].to_numpy(dtype=float)
            margin = np.zeros_like(top1)
            correct = df["_correct"].to_numpy(dtype=int)

        # Confidence histograms + margin distribution.
        f1 = fig_confidence_hist(top1, correct,
                                   f"Top-1 confidence (correct vs wrong) · {title_suffix}")
        fig_save_standalone(f1, fig_dir / f"confidence_hist_{key}.html")
        f2 = fig_margin_dist(margin,
                              f"Margin (top1 - top2) · {title_suffix}")
        fig_save_standalone(f2, fig_dir / f"margin_dist_{key}.html")
        confidence_html_blocks.append(
            f"<h3>{title_suffix}</h3>"
            + fig_to_div(f1) + fig_to_div(f2))

        # Reliability diagram.
        bins = _calibration_metrics.get(key, {}).get("bins")
        if isinstance(bins, pd.DataFrame) and not bins.empty:
            f3 = fig_reliability(bins,
                                   f"Reliability · {title_suffix}")
            fig_save_standalone(f3, fig_dir / f"reliability_{key}.html")
            calibration_html_blocks.append(
                f"<h3>{title_suffix} · ECE = {_calibration_metrics[key]['ece']['display']} "
                f"· Brier = {_calibration_metrics[key]['brier']['display']}</h3>"
                + fig_to_div(f3))

        # Risk-coverage.
        curve = _coverage_curves.get(key)
        if curve is not None and not curve.empty:
            f4 = fig_risk_coverage(curve,
                                    f"Risk-coverage · {title_suffix}")
            fig_save_standalone(f4, fig_dir / f"risk_coverage_{key}.html")
            aurc_block = _aurc_payloads.get(key, {})
            coverage_html_blocks.append(
                f"<h3>{title_suffix} · AURC = "
                f"{aurc_block.get('aurc', {}).get('display', 'n/a')} · "
                f"sel-acc@90 = {aurc_block.get('selective_accuracy_90', {}).get('display', 'n/a')}</h3>"
                + fig_to_div(f4))

        # Per-class.
        pc_df = _per_class_confidence.get(key)
        if pc_df is not None and not pc_df.empty:
            f5 = fig_per_class_confidence(pc_df,
                                            f"Per-emotion mean top-1 · {title_suffix}")
            fig_save_standalone(f5, fig_dir / f"per_class_confidence_{key}.html")
            per_class_html_blocks.append(
                f"<h3>{title_suffix}</h3>"
                + fig_to_div(f5)
                + render_table(pc_df, decimals=3))

        # Per-demographic.
        if M9B_DEMOGRAPHICS_AUDIT:
            for field, slices_df in (_per_demographic_per_model.get(key)
                                       or {}).items():
                f6 = fig_per_demographic_confidence(
                    slices_df, field,
                    f"Confidence by {field} · {title_suffix}")
                fig_save_standalone(f6,
                    fig_dir / f"per_demographic_confidence_{field}_{key}.html")
                summ = (_demographic_summary.get(key, {}) or {}).get(field, {})
                badge = ("flagged" if (summ.get("disparate_confidence", {})
                                          .get("machine"))
                         else "ok")
                demographic_html_blocks.append(
                    f"<h3>{title_suffix} · {field} "
                    f"<span class='badge'>{badge}</span></h3>"
                    + fig_to_div(f6) + render_table(slices_df, decimals=3))

    # 11) qc.json.
    qc_payload = {
        "n_test_rows_per_model":
            {k: int(len(v["predictions"])) for k, v in _predictions_test.items()},
        "n_val_rows_per_model":
            {k: int(len(v["predictions"])) for k, v in _predictions_val.items()},
        "best_model_ids":
            {k: v["best"]["model_id"] for k, v in _predictions_test.items()},
        "eligibility_flags": {
            "thin_fixture_ok":   M9B_THIN_FIXTURE_OK,
            "fit_calibrator":    M9B_FIT_CALIBRATOR,
            "demographics_audit": M9B_DEMOGRAPHICS_AUDIT,
            "n_models_audited":  len(_predictions_test),
        },
    }
    _atomic_write_json(out_dir / "qc.json", qc_payload)

    # 12) HTML report.
    cross_hints_combined: list[dict] = []
    seen_signals: set[tuple] = set()
    for r in _recommendation_payloads:
        for h in r.get("hints", []) or []:
            sig = (r["model_id"], h["signal"])
            if sig in seen_signals:
                continue
            seen_signals.add(sig)
            cross_hints_combined.append({"signal": f"{r['model_id']}: {h['signal']}",
                                           "advice": h["advice"]})

    best_models_table_rows = []
    for w, kinds in best_index.items():
        for kind, lst in kinds.items():
            for entry in lst:
                row = {"window": w, "kind": kind, "rank": entry.get("rank", 1),
                       "model_id": entry.get("model_id")}
                if kind == "classifier":
                    row["family"] = entry.get("family")
                    row["strategy"] = entry.get("strategy")
                else:
                    row["arch"] = entry.get("arch")
                best_models_table_rows.append(row)
    best_models_table_df = pd.DataFrame(best_models_table_rows)

    confidence_html = "\\n".join(confidence_html_blocks) \\
        or "<p><em>(no confidence figures)</em></p>"
    calibration_html = "\\n".join(calibration_html_blocks) \\
        or "<p><em>(no reliability diagrams)</em></p>"
    coverage_html = "\\n".join(coverage_html_blocks) \\
        or "<p><em>(no risk-coverage curves)</em></p>"
    per_class_html = "\\n".join(per_class_html_blocks) \\
        or "<p><em>(no per-class breakdown)</em></p>"
    demographic_html = ("\\n".join(demographic_html_blocks)
                         if demographic_html_blocks else "")

    summary_text = (
        f"Audited <b>{len(_predictions_test)}</b> best model(s) on the test "
        f"partition (top-K={M9B_TOP_K}). "
        + (f"Fitted post-hoc calibrators are saved in "
            f"<code>fitted_calibrators/</code>."
            if M9B_FIT_CALIBRATOR and _fitted_calibrators
            else "Calibrator fitting was disabled — recommendations only."))

    elapsed = (datetime.now(timezone.utc) - t0).total_seconds()

    rep_ctx = {
        "run_id":             run_folder.name,
        "m9b_id":             m9b_id,
        "m9_id":              m9_id,
        "m8a_id":             _m9_manifest.get("m8a_id", "(none)"),
        "m8b_id":             _m9_manifest.get("m8b_id", "(none)"),
        "top_k":              M9B_TOP_K,
        "fit_calibrator":     M9B_FIT_CALIBRATOR,
        "demographics_audit": M9B_DEMOGRAPHICS_AUDIT,
        "n_best_models":      len(_predictions_test),
        "created_at":         t0.isoformat(),
        "elapsed_s":          round(elapsed, 1),
        "summary_text":       summary_text,
        "best_models_table":  render_table(best_models_table_df, decimals=3),
        "confidence_html":    confidence_html,
        "calibration_html":   calibration_html,
        "coverage_html":      coverage_html,
        "per_class_html":     per_class_html,
        "demographic_html":   demographic_html,
        "recommendations_html": render_recommendations_section(_recommendation_payloads),
        "cross_hints":        cross_hints_combined,
        "qc_text":            json.dumps(qc_payload, indent=2, default=str),
    }
    report_html = render_m9b_report(**rep_ctx)
    _atomic_write_text(out_dir / "confidence_report.html", report_html)

    # 13) Manifest.
    manifest = {
        "source_tag":         M9B_SOURCE_TAG,
        "model_id":           m9b_id,
        "source_run":         run_folder.name,
        "m9_id":              m9_id,
        "m8a_id":             _m9_manifest.get("m8a_id"),
        "m8b_id":             _m9_manifest.get("m8b_id"),
        "best_models":        best_index,
        "top_k":              int(M9B_TOP_K),
        "fit_calibrator":     bool(M9B_FIT_CALIBRATOR),
        "demographics_audit": bool(M9B_DEMOGRAPHICS_AUDIT),
        "n_models_audited":   len(_predictions_test),
        "n_test_rows_per_model": qc_payload["n_test_rows_per_model"],
        "seed":               int(M9B_SEED),
        "packages":           _packages_snapshot(),
        "elapsed_s":          round(elapsed, 1),
        "created_at":         t0.isoformat(),
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


if M9B_SKIPPED:
    print("(code-finalise skipped.)")
else:
    _m9b_save_report = run_m9b(_run_folder, M9B_M9_ID,
                                  {"seed": M9B_SEED})
    print(f"wrote confidence/{_m9b_save_report['model_id']}  "
          f"(audited {_m9b_save_report['n_models_audited']} models)")
'''


# ─────────────────── 27. code-verify ───────────────────────────────────
CODE_VERIFY = '''if M9B_SKIPPED or _m9b_save_report is None:
    print("(code-verify skipped — M9b not running.)")
else:
    cf_dir = _run_folder / "confidence" / _m9b_save_report["model_id"]
    man = json.loads((cf_dir / "manifest.json").read_text())
    assert man["source_tag"] == M9B_SOURCE_TAG, man
    assert man["source_run"] == _run_folder.name, man
    assert man["m9_id"] == M9B_M9_ID, man

    # Best-models index.
    best = json.loads((cf_dir / "best_models.json").read_text())
    assert isinstance(best, dict), best

    # At least one predictions parquet.
    preds = list((cf_dir / "predictions").glob("*.parquet"))
    if not M9B_THIN_FIXTURE_OK:
        assert preds, "no predictions parquets written"

    # Calibration + coverage + recommendations exist when there were
    # predictions.
    if preds:
        assert (cf_dir / "calibration").exists(), cf_dir / "calibration"
        assert (cf_dir / "coverage").exists(), cf_dir / "coverage"
        assert (cf_dir / "recommendations").exists(), cf_dir / "recommendations"
        rec_files = list((cf_dir / "recommendations").glob("calibration_*.json"))
        assert rec_files, "no recommendation JSON files"
        for p in rec_files:
            obj = json.loads(p.read_text())
            assert obj.get("method") in {"none", "platt", "isotonic",
                                          "temperature", "per_slice_platt"}, obj
            assert obj.get("reason"), obj
        summ_md = cf_dir / "recommendations" / "summary.md"
        assert summ_md.exists() and summ_md.stat().st_size > 0, summ_md

    rpt = cf_dir / "confidence_report.html"
    assert rpt.exists(), rpt
    min_bytes = 1_500 if M9B_THIN_FIXTURE_OK else 30_000
    assert rpt.stat().st_size > min_bytes, (rpt.stat().st_size, min_bytes)

    qc = json.loads((cf_dir / "qc.json").read_text())
    assert "n_test_rows_per_model" in qc, qc
    assert "best_model_ids" in qc, qc

    print(f"ALL M9b DISK CHECKS PASSED ({len(preds)} predictions parquets)")
'''


# ──────────────────────────── Build the notebook ───────────────────────
def build() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(MD_INTRO,                   id="md-intro"),
        new_code_cell(CODE_SETUP,                     id="code-setup"),
        new_markdown_cell(MD_DESIGN,                  id="md-design"),
        new_code_cell(CODE_HELPERS_IO,                id="code-helpers-io"),
        new_code_cell(CODE_HELPERS_LOAD,              id="code-helpers-load"),
        new_code_cell(CODE_HELPERS_DEVICE,            id="code-helpers-device"),
        new_code_cell(CODE_HELPERS_REPLAY,            id="code-helpers-pipeline-replay"),
        new_code_cell(CODE_HELPERS_INFERENCE,         id="code-helpers-inference"),
        new_code_cell(CODE_HELPERS_BEST,              id="code-helpers-best-model"),
        new_code_cell(CODE_HELPERS_CONFIDENCE,        id="code-helpers-confidence"),
        new_code_cell(CODE_HELPERS_CALIBRATION,       id="code-helpers-calibration"),
        new_code_cell(CODE_HELPERS_COVERAGE,          id="code-helpers-coverage"),
        new_code_cell(CODE_HELPERS_CALIBRATOR,        id="code-helpers-calibrator"),
        new_code_cell(CODE_HELPERS_FAIRNESS,          id="code-helpers-fairness"),
        new_code_cell(CODE_HELPERS_RECOMMEND,         id="code-helpers-recommend"),
        new_code_cell(CODE_HELPERS_VIZ,               id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_REPORT,            id="code-helpers-report"),
        new_markdown_cell(MD_MENU,                    id="md-menu"),
        new_code_cell(CODE_MENU,                      id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,             id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,                      id="code-load"),
        new_code_cell(CODE_FEATURES_INFERENCE,        id="code-features-and-inference"),
        new_code_cell(CODE_CONFIDENCE_CALIBRATION,    id="code-confidence-and-calibration"),
        new_code_cell(CODE_COVERAGE,                  id="code-coverage"),
        new_code_cell(CODE_FAIRNESS,                  id="code-fairness"),
        new_code_cell(CODE_RECOMMENDATIONS,           id="code-recommendations"),
        new_code_cell(CODE_FINALISE,                  id="code-finalise"),
        new_code_cell(CODE_VERIFY,                    id="code-verify"),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"wrote {NB_PATH}  ({len(nb.cells)} cells)")


if __name__ == "__main__":
    build()
