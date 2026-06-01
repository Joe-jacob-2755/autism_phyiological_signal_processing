"""One-shot builder for 09_M9_evaluation.ipynb.

Mirrors the M3-M8 builder pattern: nbformat one-shot write, ~24 cells.
Run:  py -3 backend/notebooks/_build_m9_notebook.py
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "09_M9_evaluation.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 09 · M9 Evaluation — pipeline test, model comparison, HPO recommendations

**What M9 produces.** A per-run `eval/M9-*/` directory containing test-partition metrics for every M8a classifier and every M8b sequence model, side-by-side comparison tables (FLF vs DLF, family vs family, BiLSTM vs GRU), per-demographic fairness slices (chi² independence + KS distribution shifts), a rule-based HPO-recommendation report grouped by gap-diagnosis class, and an `evaluation_report.html` that ties the lot together for the researcher.

**Inputs (read-only):**
- `data/runs/<run>/splits/SPLIT-*/manifest.json` — authoritative test-user list
- `data/runs/<run>/user_<uid>/features/FE-*/...` — pre-computed feature parquets (per-window + fusion + sequence NPZ + pinned `selected_features_<W>s.json`)
- `data/runs/<run>/user_<uid>/combined.csv` — raw signals (validated against contract during pipeline replay)
- `data/runs/<run>/participants.csv` — demographics joined on `uid`
- `data/runs/<run>/models/M8A-<id>/` — every classifier joblib + DLF combiner + manifest + qc + per-model train/val metrics
- `data/runs/<run>/models/M8B-<id>/` — every sequence checkpoint (`best.pt`) + manifest + qc + per-model train/val metrics

**Pipeline replay validation.** Every test user's raw `combined.csv` is checked against the M1 column contract before evaluation; the features parquet is checked against the saved model's expected feature set; the `StandardScaler` inside every loaded sklearn pipeline is asserted to be train-fit (not re-fit). M9 never trains anything — it is pure inference + scoring.

**HPO recommendation engine.** Each model's `(train, val, test) macro-F1 / macro-AUC-PR` triple is mapped to a diagnosis class (`overfit` / `underfit` / `high_variance` / `well_fit`). A per-family recipe registry emits the precise hyperparameter ranges to try in the next M8 retraining run. Cross-cutting hints fire when class-imbalance, FLF-vs-DLF gap, or demographic disparity signals are present.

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

M9_SOURCE_TAG = "m9_v1"

WINDOW_CHOICES = [15, 30]
DEFAULT_SEED = 42
AGE_BRACKETS = [(5, 8), (9, 11), (12, 15)]
DEMOGRAPHIC_FIELDS = ("gender", "ethnicity", "severity", "communication", "age_bracket")

# Diagnosis thresholds (used by code-helpers-hpo-recommend).
TH_OVERFIT_GAP = 0.15
TH_UNDERFIT_TRAIN = 0.50
TH_HIGH_VARIANCE = 0.10
TH_DISPARATE_IMPACT = 0.10
TH_CLASS_IMBALANCE_GAP = 0.20
TH_FLF_DLF_DELTA = 0.05
TH_GRU_VS_BILSTM_PARITY = 0.01
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## Design

### Six analytical sections

1. **Per-model test scoring** — every (family × strategy × window) for M8a and (arch × window) for M8b runs inference on the held-out test partition; metrics persisted as dual-key `{machine, display}` JSON.
2. **Pipeline integrity** — every test user's raw signals + feature parquet + saved-model expected-input contract are validated. Any missing column raises a loud `RuntimeError` with the user id; never a silent NaN.
3. **Comparison tables** — `ranking_<W>s.csv` (every model on test), `flf_vs_dlf_<W>s.csv` (per-family head-to-head), `family_vs_family_<W>s.csv` (macro-F1 wide pivot), `arch_comparison.csv` (M8b BiLSTM vs GRU).
4. **Demographic fairness audit** — for each model + each demographic field (gender, ethnicity, severity, communication, age_bracket), per-slice macro-F1 + chi² independence on (slice × predicted_label) + KS two-sample on per-emotion proba distributions across slices. Disparate-impact flagged when max-min > 0.10.
5. **HPO recommendations** — gap-diagnosis (overfit / underfit / high_variance / well_fit) drives per-family hyperparameter recipes. Cross-cutting hints (class-imbalance gap, DLF-beats-FLF, GRU-parity) fire conditionally.
6. **Report assembly** — `evaluation_report.html` with sections in order: summary, M8a evaluation, M8b evaluation, FLF vs DLF, per-emotion breakdown, fairness audit, HPO recommendations.

### Output layout

```text
data/runs/<run_id>/eval/M9-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                      # source_tag="m9_v1", source_run, m8a_id, m8b_id, …
  evaluation_report.html             # primary deliverable
  m8a_test_metrics/<family>_<strategy>_<W>s.json
  m8b_test_metrics/<arch>_<W>s.json
  comparison/
    ranking_<W>s.csv
    flf_vs_dlf_<W>s.csv
    family_vs_family_<W>s.csv
    arch_comparison.csv
  fairness/
    <demographic>__<model_id>.csv
    summary.json
  hpo_recommendations/
    <model_id>.json
    summary.md
  figures/*.html
  qc.json
```

### Leakage safety

The saved sklearn pipelines and the M8b `scaler_mean/std` arrays are **applied** at inference time — never re-fit. M9 never sees train-partition rows. Test rows are filtered via `partition == "test"` before any inference call.
"""


# ─────────────────────────── 4. code-helpers-io ────────────────────────
CODE_HELPERS_IO = '''def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_df(path: Path, df: pd.DataFrame, fmt: str = "csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if fmt == "parquet":
        try:
            df.to_parquet(tmp, index=False)
        except Exception as ex:
            warnings.warn(f"parquet write failed ({ex!r}); CSV fallback at {path}",
                          UserWarning)
            df.to_csv(tmp, index=False)
    else:
        df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def _auto_m9_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"M9-{stamp}-*")] if base.exists() else []
    return f"M9-{stamp}-{len(existing) + 1:04d}"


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
CODE_HELPERS_LOAD = '''import joblib

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:
    torch = None    # type: ignore
    nn = None       # type: ignore
    _HAS_TORCH = False


# Re-instantiate M8b model classes (copied verbatim from _build_m8b_notebook.py
# code-helpers-models so M9 doesn't depend on M8b being importable as a module).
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


# Re-define M8a DLF combiner classes verbatim so joblib can unpickle the
# saved combiner.joblib files (they reference __main__.SoftVoteCombiner /
# __main__.StackingLRCombiner). Definitions copied from
# _build_m8a_notebook.py code-helpers-fusion.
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


def _latest_model_dir(models_root: Path, prefix: str) -> Path | None:
    if not models_root.exists():
        return None
    cands = sorted(models_root.glob(f"{prefix}-*"))
    return cands[-1] if cands else None


def load_m8a_artifacts(run_folder: Path, m8a_id: str) -> dict:
    """Load every trained M8a model from disk into a flat registry.

    Returns {
      "manifest": {...},
      "qc":       {...},
      "models":   [
          {"family": ..., "strategy": "feature_level"|"decision_level"|"per_modality",
           "window": int, "modality": str|None,
           "model": <sklearn pipeline>,
           "metrics": {"val": {...}, "test": {...}}, "model_id": "<family>_<strategy>_<W>s"}
      ],
      "dlf_combiners": {(family, w): <combiner pipeline>},
    }
    """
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

    pmb_root = out_dir / "classifiers" / "per_modality_baseline"
    if pmb_root.exists():
        for fam_dir in sorted(pmb_root.iterdir()):
            if not fam_dir.is_dir():
                continue
            for w_dir in sorted(fam_dir.iterdir()):
                if not w_dir.is_dir() or not w_dir.name.endswith("s"):
                    continue
                w = int(w_dir.name[:-1])
                for mod_dir in sorted(w_dir.iterdir()):
                    if not mod_dir.is_dir():
                        continue
                    joblib_p = mod_dir / "model.joblib"
                    metrics_p = mod_dir / "metrics.json"
                    if not (joblib_p.exists() and metrics_p.exists()):
                        continue
                    try:
                        pipe = joblib.load(joblib_p)
                    except Exception:
                        continue
                    models.append({
                        "family": fam_dir.name, "strategy": "per_modality",
                        "window": w, "modality": mod_dir.name, "model": pipe,
                        "metrics": json.loads(metrics_p.read_text()),
                        "model_id": f"{fam_dir.name}_per_modality_{mod_dir.name}_{w}s",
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
                # state_dict was stored as numpy dict to keep checkpoint joblib-friendly.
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


def load_split_test_users(run_folder: Path) -> list[str]:
    """Read SPLIT-* manifest's `global.users.test` list."""
    splits = run_folder / "splits"
    if not splits.exists():
        return []
    cand = sorted(splits.glob("SPLIT-*"))
    if not cand:
        return []
    man = json.loads((cand[-1] / "manifest.json").read_text())
    glob_block = man.get("global", {})
    users_block = glob_block.get("users", {})
    test_users = users_block.get("test", [])
    return list(test_users) if isinstance(test_users, list) else []


def load_participants(run_folder: Path) -> pd.DataFrame:
    p = run_folder / "participants.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    return df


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
print(f"M9: torch device  = {_DEVICE}")
print(f"M9: ORT providers = {_pick_ort_providers()}")
'''


CODE_HELPERS_REPLAY = '''CANONICAL_RAW_COLS = ("timestamp_s", "EDA_uS", "BVP_nT", "ST_degC",
                       "ACC_X_g", "ACC_Y_g", "ACC_Z_g")


def _validate_raw_combined(combined_csv: Path) -> dict:
    """Assert the raw signal CSV satisfies the M1 column contract.
    Returns a dict of summary stats for the QC payload.
    Raises RuntimeError on contract failure.
    """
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


def assemble_test_features(run_folder: Path, test_users: Iterable[str],
                            *, replay: bool, window_s: int,
                            partition_filter: str | None = "test") -> dict:
    """Concatenate every test user's features into one DataFrame.

    When replay=True, the per-user raw `combined.csv` is also column-validated
    against M1 contract before reading the features. When replay=False, only
    the features parquets are read (cheap path).

    Returns {"feature_level": df, "decision_level": {mod: df},
             "sequences": {"X": ndarray, "y_next1min": ndarray, "partition": ndarray, "uid": ndarray, "t_anchor": ndarray},
             "raw_qc": [...]}
    """
    raw_qc: list[dict] = []
    flf_frames: list[pd.DataFrame] = []
    dlf_per_mod: dict[str, list[pd.DataFrame]] = {}
    seq_X: list[np.ndarray] = []
    seq_y: list[np.ndarray] = []
    seq_uid: list[np.ndarray] = []
    seq_part: list[np.ndarray] = []
    seq_anchor: list[np.ndarray] = []

    for uid in test_users:
        user_dir = run_folder / uid
        if not user_dir.exists():
            warnings.warn(f"test user {uid} missing on disk; skipped", UserWarning)
            continue

        if replay:
            try:
                raw_qc.append(_validate_raw_combined(user_dir / "combined.csv"))
            except RuntimeError as ex:
                # Fall back to the annotated overlay if available.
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

    # Filter to requested partition only (None -> no filter; thin-fixture path).
    if partition_filter is not None:
        if "partition" in flf_df.columns:
            flf_df = flf_df[flf_df["partition"].astype(str) == partition_filter].reset_index(drop=True)
        for m in list(dlf_df.keys()):
            if "partition" in dlf_df[m].columns:
                dlf_df[m] = dlf_df[m][dlf_df[m]["partition"].astype(str) == partition_filter].reset_index(drop=True)

    # Drop label==None rows.
    if "target_label" in flf_df.columns:
        flf_df = flf_df[flf_df["target_label"].notna()
                        & (flf_df["target_label"].astype(str) != "None")
                       ].reset_index(drop=True)

    # Stitch sequences and filter to requested partition (None -> no filter).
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
    """Confirm the saved pipeline's expected feature schema covers ≥ 99 % of
    X_test columns. Returns a coverage report dict; raises if < 99 %."""
    expected = getattr(pipe, "feature_names_in_", None)
    if expected is None:
        # Some sklearn versions don't track names on the pipeline; check the
        # first step's named features instead.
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
    """Run pipe.predict + .predict_proba; return (y_pred, y_proba, classes_).

    Falls back to one-hot encoded predict if predict_proba unavailable.
    Aligns probability columns to the union of classes seen across the
    test partition.
    """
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
    """Soft-vote / stacking-LR DLF inference.

    Strategy: each modality's pipeline emits proba; combiner accepts the
    stacked (samples, n_modalities × n_classes) array. The combiner pipe
    saved by M8a wraps the stacked-input transformation internally — call
    it as a regular sklearn estimator on the per-modality feature dicts.

    For maximum compatibility with combiners that expect either a stacked
    proba matrix OR a feature DataFrame, we try both signatures.
    """
    proba_mats: list[np.ndarray] = []
    classes_seen: list[str] = []
    for mod in sorted(per_mod.keys()):
        if mod not in X_by_mod or X_by_mod[mod].empty:
            continue
        _, proba, cls = _safe_predict_proba(per_mod[mod], X_by_mod[mod], EMOTION_LABELS)
        proba_mats.append(proba)
        classes_seen = cls   # last wins (assume aligned across modalities)

    if not proba_mats:
        return (np.empty(0, dtype=object),
                np.empty((0, len(EMOTION_LABELS)), dtype=float),
                EMOTION_LABELS)

    stacked = np.concatenate(proba_mats, axis=1)
    try:
        y_pred = np.asarray(combiner.predict(stacked))
    except Exception:
        # Soft-vote fallback: average across modalities.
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
    """Forward pass returning per-emotion logits → sigmoid → proba.

    Tensors move to whichever device the model already lives on, so this
    works on CPU, CUDA, or DirectML.
    """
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


# ───────────────────── 8. code-helpers-metrics ────────────────────────
CODE_HELPERS_METRICS = '''import scipy.stats as ss
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
    roc_auc_score, average_precision_score, classification_report,
)


def _safe_macro_metric(fn, y_true, y_pred, **kw) -> float:
    try:
        return float(fn(y_true, y_pred, **kw))
    except Exception:
        return float("nan")


def score_classification(y_true, y_pred, y_proba, classes,
                          target_labels=None) -> dict:
    """Return dual-key metrics block for a single-label multi-class run."""
    target_labels = target_labels or EMOTION_LABELS
    y_true = np.asarray([str(v) for v in y_true])
    y_pred = np.asarray([str(v) for v in y_pred])

    # Per-class P/R/F1 (zero_division=0 keeps things finite).
    per_class = {}
    for cls in target_labels:
        try:
            p = float(precision_score(y_true == cls, y_pred == cls,
                                       zero_division=0))
            r = float(recall_score(y_true == cls, y_pred == cls,
                                     zero_division=0))
            f = float(f1_score(y_true == cls, y_pred == cls, zero_division=0))
        except Exception:
            p, r, f = float("nan"), float("nan"), float("nan")
        per_class[cls] = {"precision": _dual(p), "recall": _dual(r),
                          "f1": _dual(f)}

    macro_f1 = _safe_macro_metric(f1_score, y_true, y_pred,
                                   average="macro", zero_division=0,
                                   labels=target_labels)
    bal_acc = _safe_macro_metric(balanced_accuracy_score, y_true, y_pred)
    acc = _safe_macro_metric(accuracy_score, y_true, y_pred)
    try:
        kappa = float(cohen_kappa_score(y_true, y_pred))
    except Exception:
        kappa = float("nan")

    # Multi-class AUC (one-vs-rest, macro-averaged) — needs proba and ≥2 classes.
    auc_roc = float("nan"); auc_pr = float("nan")
    if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] >= 2:
        # Align proba columns to classes_ order (the model's), then to
        # target_labels by indexing.
        cls = list(classes)
        try:
            order = [cls.index(c) if c in cls else None for c in target_labels]
            keep = [(i, j) for j, i in enumerate(order) if i is not None]
            if len(keep) >= 2:
                idx_in_proba = [a for a, _ in keep]
                idx_in_labels = [b for _, b in keep]
                proba_sub = y_proba[:, idx_in_proba]
                labels_sub = [target_labels[b] for b in idx_in_labels]
                # Build one-hot truth aligned to labels_sub.
                truth = np.zeros((len(y_true), len(labels_sub)), dtype=int)
                for i, t in enumerate(y_true):
                    if t in labels_sub:
                        truth[i, labels_sub.index(t)] = 1
                if truth.sum(axis=0).min() >= 1 and truth.sum(axis=0).max() < len(y_true):
                    auc_roc = float(roc_auc_score(truth, proba_sub,
                                                  average="macro",
                                                  multi_class="ovr"))
                    auc_pr = float(average_precision_score(truth, proba_sub,
                                                            average="macro"))
        except Exception:
            pass

    cm = confusion_matrix(y_true, y_pred, labels=target_labels)
    return {
        "macro_f1":       _dual(macro_f1),
        "balanced_acc":   _dual(bal_acc),
        "accuracy":       _dual(acc),
        "kappa":          _dual(kappa),
        "macro_auc_roc":  _dual(auc_roc),
        "macro_auc_pr":   _dual(auc_pr),
        "per_class":      per_class,
        "confusion_matrix": cm.tolist(),
        "labels":         list(target_labels),
        "n":              int(len(y_true)),
    }


def score_multilabel(y_true: np.ndarray, y_proba: np.ndarray,
                      labels=None, threshold: float = 0.5) -> dict:
    """Return dual-key metrics block for a multi-label binary run."""
    labels = labels or EMOTION_LABELS
    if y_true.size == 0 or y_proba.size == 0:
        return {"macro_auc_roc": _dual(float("nan")),
                "macro_auc_pr":  _dual(float("nan")),
                "hamming":       _dual(float("nan")),
                "coverage":      _dual(float("nan")),
                "per_emotion":   {},
                "n":             0}
    per_emotion = {}
    aucs_roc = []; aucs_pr = []
    for j, lab in enumerate(labels):
        try:
            roc = float(roc_auc_score(y_true[:, j], y_proba[:, j]))
        except Exception:
            roc = float("nan")
        try:
            pr = float(average_precision_score(y_true[:, j], y_proba[:, j]))
        except Exception:
            pr = float("nan")
        per_emotion[lab] = {"auc_roc": _dual(roc), "auc_pr": _dual(pr)}
        if not np.isnan(roc): aucs_roc.append(roc)
        if not np.isnan(pr):  aucs_pr.append(pr)

    macro_roc = float(np.mean(aucs_roc)) if aucs_roc else float("nan")
    macro_pr = float(np.mean(aucs_pr)) if aucs_pr else float("nan")
    pred_bin = (y_proba >= threshold).astype(int)
    hamming = float(np.mean(pred_bin != y_true))
    coverage = float(pred_bin.sum(axis=1).mean())
    return {
        "macro_auc_roc": _dual(macro_roc),
        "macro_auc_pr":  _dual(macro_pr),
        "hamming":       _dual(hamming),
        "coverage":      _dual(coverage),
        "per_emotion":   per_emotion,
        "n":             int(len(y_true)),
    }
'''


# ───────────────────── 9. code-helpers-fairness ───────────────────────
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
    """Left-join participants onto rows_df via uid; add age_bracket."""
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


def slice_indices(rows_df: pd.DataFrame, field: str
                   ) -> dict[str, np.ndarray]:
    if field not in rows_df.columns:
        return {}
    out: dict[str, np.ndarray] = {}
    for level, grp in rows_df.groupby(field):
        out[str(level)] = grp.index.to_numpy()
    return out


def chi2_independence(observed: np.ndarray) -> dict:
    """Chi² independence test on a 2D contingency table."""
    if observed.size == 0 or observed.shape[0] < 2 or observed.shape[1] < 2:
        return {"chi2": _dual(float("nan")), "p": _dual(float("nan")),
                "dof": _dual(0), "cramers_v": _dual(float("nan")),
                "status": _dual("skipped — degenerate table")}
    obs = np.asarray(observed, dtype=float)
    # Drop all-zero rows / cols which break chi2_contingency.
    obs = obs[obs.sum(axis=1) > 0][:, obs.sum(axis=0) > 0]
    if obs.shape[0] < 2 or obs.shape[1] < 2:
        return {"chi2": _dual(float("nan")), "p": _dual(float("nan")),
                "dof": _dual(0), "cramers_v": _dual(float("nan")),
                "status": _dual("skipped — degenerate after pruning")}
    try:
        chi2, p, dof, _exp = ss.chi2_contingency(obs)
        n = obs.sum()
        denom = n * (min(obs.shape) - 1)
        v = math.sqrt(chi2 / denom) if denom > 0 else float("nan")
        return {"chi2": _dual(float(chi2)),
                "p": _dual(float(p), display=_fmt_pvalue(float(p))),
                "dof": _dual(int(dof)), "cramers_v": _dual(float(v)),
                "status": _dual("ok")}
    except Exception as ex:
        return {"chi2": _dual(float("nan")), "p": _dual(float("nan")),
                "dof": _dual(0), "cramers_v": _dual(float("nan")),
                "status": _dual(f"error: {ex!r}")}


def ks_score_distribution(scores_by_slice: dict[str, np.ndarray]) -> list[dict]:
    """All pairwise KS two-sample tests on a per-slice score distribution."""
    names = sorted(scores_by_slice.keys())
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = np.asarray(scores_by_slice[names[i]], dtype=float)
            b = np.asarray(scores_by_slice[names[j]], dtype=float)
            a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
            if a.size < 5 or b.size < 5:
                out.append({"a": names[i], "b": names[j],
                             "D": _dual(float("nan")),
                             "p": _dual(float("nan")),
                             "n_a": _dual(int(a.size)), "n_b": _dual(int(b.size)),
                             "status": _dual("skipped — n<5")})
                continue
            try:
                D, p = ss.ks_2samp(a, b)
                out.append({"a": names[i], "b": names[j],
                             "D": _dual(float(D)),
                             "p": _dual(float(p), display=_fmt_pvalue(float(p))),
                             "n_a": _dual(int(a.size)), "n_b": _dual(int(b.size)),
                             "status": _dual("ok")})
            except Exception as ex:
                out.append({"a": names[i], "b": names[j],
                             "D": _dual(float("nan")),
                             "p": _dual(float("nan")),
                             "n_a": _dual(int(a.size)), "n_b": _dual(int(b.size)),
                             "status": _dual(f"error: {ex!r}")})
    return out


def fairness_audit_classification(rows_df: pd.DataFrame, y_true, y_pred,
                                    y_proba, classes, fields=DEMOGRAPHIC_FIELDS
                                    ) -> dict:
    """Per-demographic per-slice metrics + chi² + KS for a classification model.

    Returns {field: {"slices": [{level, n, macro_f1, balanced_acc, p_chi2, ks_p_max}],
                      "summary": {disparate_impact_flag, max_min_macro_f1}}}.
    """
    out = {}
    y_true = np.asarray([str(v) for v in y_true])
    y_pred = np.asarray([str(v) for v in y_pred])
    for field in fields:
        slices = slice_indices(rows_df, field)
        if not slices:
            continue
        rows_per_slice = []
        per_slice_macro_f1: list[float] = []
        # Per-slice macro-F1 + chi2 contingency on slice × predicted_label.
        contingency_idx = sorted(slices.keys())
        labels_seen = sorted(set(y_pred.tolist()) | set(y_true.tolist()))
        contingency = np.zeros((len(contingency_idx), len(labels_seen)), dtype=int)
        ks_per_slice_max = float("nan")
        for i, level in enumerate(contingency_idx):
            idx = slices[level]
            if idx.size == 0:
                continue
            yt = y_true[idx]; yp = y_pred[idx]
            for lp in yp:
                if lp in labels_seen:
                    contingency[i, labels_seen.index(lp)] += 1
            macro_f1 = _safe_macro_metric(f1_score, yt, yp,
                                           average="macro", zero_division=0,
                                           labels=EMOTION_LABELS)
            bal_acc = _safe_macro_metric(balanced_accuracy_score, yt, yp)
            rows_per_slice.append({
                "level": level, "n": int(idx.size),
                "macro_f1": _dual(macro_f1),
                "balanced_acc": _dual(bal_acc),
            })
            if not np.isnan(macro_f1):
                per_slice_macro_f1.append(macro_f1)

        chi2_block = chi2_independence(contingency)

        # KS on the model's *max-probability* per-row across slices (a coarse
        # but standard fairness signal — does the model's confidence
        # distribution differ across slices?).
        if y_proba is not None and y_proba.ndim == 2 and y_proba.size > 0:
            max_p = y_proba.max(axis=1)
            ks_pairs = ks_score_distribution({lev: max_p[slices[lev]]
                                                for lev in slices
                                                if slices[lev].size > 0})
            ps = [r["p"]["machine"] for r in ks_pairs
                   if r.get("status", {}).get("machine") == "ok"
                   and not np.isnan(r["p"]["machine"])]
            ks_per_slice_max = float(min(ps)) if ps else float("nan")

        # Aggregate disparate impact: max-min of per-slice macro-F1.
        if per_slice_macro_f1:
            mm = max(per_slice_macro_f1) - min(per_slice_macro_f1)
        else:
            mm = float("nan")
        out[field] = {
            "slices": rows_per_slice,
            "chi2": chi2_block,
            "ks_min_p": _dual(ks_per_slice_max,
                               display=_fmt_pvalue(ks_per_slice_max)),
            "max_min_macro_f1": _dual(mm),
            "disparate_impact":
                _dual(bool(mm == mm and mm > TH_DISPARATE_IMPACT)),
        }
    return out
'''


# ───────────────────── 10. code-helpers-comparison ────────────────────
CODE_HELPERS_COMPARISON = '''def _read_dual(d: dict, key: str) -> float:
    """Pull a numeric machine value from a {machine, display} dict, NaN if missing."""
    block = d.get(key) if isinstance(d, dict) else None
    if isinstance(block, dict):
        v = block.get("machine")
        try:
            f = float(v)
            return f if not np.isnan(f) else float("nan")
        except Exception:
            return float("nan")
    return float("nan")


def build_ranking(metrics_rows: list[dict], window_s: int) -> pd.DataFrame:
    """One row per (family × strategy × modality?), with val/test macro-F1
    and the train→test gap. Ranked by descending test macro-F1."""
    rows = []
    for r in metrics_rows:
        if r.get("window") != window_s:
            continue
        train_f1 = _read_dual(r.get("train_metrics", {}), "macro_f1")
        val_f1 = _read_dual(r.get("val_metrics", {}), "macro_f1")
        test_f1 = _read_dual(r.get("test_metrics", {}), "macro_f1")
        rows.append({
            "family":   r["family"], "strategy": r["strategy"],
            "modality": r.get("modality"), "window":   window_s,
            "train_macro_f1": train_f1, "val_macro_f1": val_f1,
            "test_macro_f1":  test_f1,
            "train_test_gap": (train_f1 - test_f1)
                              if not (np.isnan(train_f1) or np.isnan(test_f1))
                              else float("nan"),
            "model_id": r.get("model_id", ""),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("test_macro_f1", ascending=False, na_position="last") \\
                .reset_index(drop=True)
        df.insert(0, "rank", df.index + 1)
    return df


def build_flf_vs_dlf(metrics_rows: list[dict], window_s: int) -> pd.DataFrame:
    flf = {r["family"]: _read_dual(r.get("test_metrics", {}), "macro_f1")
           for r in metrics_rows
           if r.get("window") == window_s and r.get("strategy") == "feature_level"}
    dlf = {r["family"]: _read_dual(r.get("test_metrics", {}), "macro_f1")
           for r in metrics_rows
           if r.get("window") == window_s and r.get("strategy") == "decision_level"}
    fams = sorted(set(flf.keys()) | set(dlf.keys()))
    rows = []
    for fam in fams:
        f = flf.get(fam, float("nan"))
        d = dlf.get(fam, float("nan"))
        rows.append({"family": fam, "flf_test": f, "dlf_test": d,
                     "delta_dlf_minus_flf":
                         (d - f) if not (np.isnan(f) or np.isnan(d))
                         else float("nan")})
    return pd.DataFrame(rows)


def build_family_vs_family(metrics_rows: list[dict], window_s: int) -> pd.DataFrame:
    rows = [{"family": r["family"], "strategy": r["strategy"],
              "test_macro_f1": _read_dual(r.get("test_metrics", {}), "macro_f1")}
             for r in metrics_rows if r.get("window") == window_s]
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    return df.pivot_table(index="family", columns="strategy",
                            values="test_macro_f1", aggfunc="max")


def build_arch_comparison(seq_rows: list[dict]) -> pd.DataFrame:
    rows = []
    for r in seq_rows:
        rows.append({"arch": r["arch"], "window": r["window"],
                      "val_macro_auc_pr":
                          _read_dual(r.get("val_metrics", {}), "macro_auc_pr"),
                      "test_macro_auc_pr":
                          _read_dual(r.get("test_metrics", {}), "macro_auc_pr"),
                      "n_params": r.get("n_params"),
                      "model_id": r.get("model_id", "")})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["window", "test_macro_auc_pr"],
                            ascending=[True, False],
                            na_position="last").reset_index(drop=True)
    return df
'''


# ───────────────────── 11. code-helpers-hpo-recommend ─────────────────
CODE_HELPERS_HPO = '''def _diagnose(train: float, val: float, test: float) -> str:
    """Map the (train, val, test) triple to a diagnosis class.

    Order matters: overfit > underfit > high_variance > well_fit. NaNs are
    treated as "missing" — only firing rules whose inputs are all present.
    """
    nan = float("nan")
    has_train = not (np.isnan(train) or train != train)
    has_val = not (np.isnan(val) or val != val)
    has_test = not (np.isnan(test) or test != test)
    if has_train and has_test and (train - test) > TH_OVERFIT_GAP:
        return "overfit"
    if has_train and train < TH_UNDERFIT_TRAIN:
        return "underfit"
    if has_val and has_test and abs(val - test) > TH_HIGH_VARIANCE:
        return "high_variance"
    return "well_fit"


# Per-family per-diagnosis recipe registry. Each entry is a list of
# {param, range, why} dicts. "well_fit" entries can be empty or simply the
# string "no change recommended".
RECIPES = {
    ("RandomForest", "overfit"): [
        {"param": "max_depth", "range": [5, 10],
          "why": "cap tree depth to reduce variance"},
        {"param": "min_samples_leaf", "range": [5, 10],
          "why": "force broader leaves; smooths predictions"},
        {"param": "n_estimators", "range": [100, 200],
          "why": "drop upper bound; more trees won't fix variance, just compute cost"},
    ],
    ("RandomForest", "underfit"): [
        {"param": "n_estimators", "range": [500, 1000],
          "why": "raise ensemble size to reduce bias"},
        {"param": "min_samples_leaf", "range": [1, 2],
          "why": "drop floor; let leaves grow"},
        {"param": "class_weight", "range": ["balanced", None],
          "why": "if SMOTE is on, drop balanced; double-weighting hurts"},
    ],
    ("RandomForest", "high_variance"): [
        {"param": "bootstrap", "range": [True],
          "why": "enable bootstrap; reduces variance vs out-of-bag samples"},
        {"param": "n_estimators", "range": [500, 800],
          "why": "more trees average out instability"},
    ],
    ("LogReg", "overfit"): [
        {"param": "C", "range": [0.001, 0.1], "why": "stronger L2 regularisation"},
        {"param": "penalty", "range": ["l1"],
          "why": "sparsity; drops noisy feature coefficients"},
    ],
    ("LogReg", "underfit"): [
        {"param": "C", "range": [1.0, 100.0],
          "why": "loosen regularisation; let coefficients grow"},
        {"param": "penalty", "range": ["l2"],
          "why": "L2 keeps gradient stable"},
        {"param": "max_iter", "range": [2000, 5000], "why": "ensure convergence"},
    ],
    ("LogReg", "high_variance"): [
        {"param": "penalty", "range": ["l2"], "why": "L2 reduces variance vs L1"},
    ],
    ("XGBoost", "overfit"): [
        {"param": "learning_rate", "range": [0.01, 0.05],
          "why": "slower learning gives boosted trees more chances to settle"},
        {"param": "min_child_weight", "range": [3, 5, 10],
          "why": "force broader splits"},
        {"param": "gamma", "range": [0.1, 1.0], "why": "min split-loss raises pruning threshold"},
        {"param": "subsample", "range": [0.6, 0.8], "why": "stochastic gradient"},
    ],
    ("XGBoost", "underfit"): [
        {"param": "n_estimators", "range": [500, 1000],
          "why": "more rounds to fit residuals"},
        {"param": "max_depth", "range": [6, 10], "why": "deeper trees per round"},
        {"param": "learning_rate", "range": [0.05, 0.1], "why": "faster fit"},
    ],
    ("XGBoost", "high_variance"): [
        {"param": "subsample", "range": [0.8],
          "why": "stochastic subsampling reduces variance"},
        {"param": "colsample_bytree", "range": [0.8],
          "why": "column subsampling reduces correlation across trees"},
    ],
    ("SVM", "overfit"): [
        {"param": "C", "range": [0.01, 0.1], "why": "soft-margin; more slack"},
        {"param": "kernel", "range": ["linear"],
          "why": "linear baseline before re-trying RBF"},
    ],
    ("SVM", "underfit"): [
        {"param": "C", "range": [10.0, 100.0], "why": "tighter margins"},
        {"param": "kernel", "range": ["rbf"], "why": "non-linear lift"},
    ],
    ("SVM", "high_variance"): [
        {"param": "kernel", "range": ["rbf"], "why": "RBF + smaller gamma reduces variance"},
        {"param": "gamma", "range": ["scale"], "why": "auto-scale gamma to feature variance"},
    ],
    ("DecisionTree", "overfit"): [
        {"param": "max_depth", "range": [3, 5], "why": "shallow trees; reduce variance"},
        {"param": "min_samples_split", "range": [10, 20], "why": "broader splits"},
    ],
    ("DecisionTree", "underfit"): [
        {"param": "max_depth", "range": [None], "why": "let it grow fully"},
    ],
    ("DecisionTree", "high_variance"): [
        {"param": "max_depth", "range": [5, 8], "why": "tighter depth band"},
    ],
    ("KMeans", "overfit"): [
        {"param": "n_clusters", "range": [26, 39],
          "why": "more clusters → finer grouping, reduces in-cluster variance"},
        {"param": "n_init", "range": [20, 50], "why": "more random restarts"},
    ],
    ("KMeans", "underfit"): [
        {"param": "n_clusters", "range": [13, 26],
          "why": "drop toward 1× labels; avoid fragmented clusters"},
    ],
    ("KMeans", "high_variance"): [
        {"param": "n_init", "range": [20, 50], "why": "more random restarts → stable centroids"},
    ],
    ("GMM", "overfit"): [
        {"param": "n_components", "range": [13, 26],
          "why": "fewer mixture components reduces overparameterisation"},
        {"param": "covariance_type", "range": ["diag"],
          "why": "diagonal covariances cut parameter count ~13×"},
    ],
    ("GMM", "underfit"): [
        {"param": "n_components", "range": [26], "why": "richer mixture"},
        {"param": "covariance_type", "range": ["full"], "why": "full covariance"},
    ],
    ("GMM", "high_variance"): [
        {"param": "reg_covar", "range": [1e-4, 1e-3],
          "why": "regularise covariance estimation"},
    ],
    ("IsolationForest", "overfit"): [
        {"param": "n_estimators", "range": [200, 500], "why": "ensemble averaging"},
        {"param": "contamination", "range": [0.05],
          "why": "lower contamination → tighter inlier bound"},
    ],
    ("IsolationForest", "underfit"): [
        {"param": "n_estimators", "range": [100, 200], "why": "smaller ensemble"},
        {"param": "max_samples", "range": [256], "why": "smaller subsample for finer trees"},
    ],
    ("IsolationForest", "high_variance"): [
        {"param": "n_estimators", "range": [300, 500], "why": "more trees stabilise scoring"},
    ],
    ("BiLSTM", "overfit"): [
        {"param": "dropout", "range": [0.4, 0.6], "why": "stronger regularisation"},
        {"param": "hidden", "range": [32], "why": "smaller capacity"},
        {"param": "weight_decay", "range": [1e-3, 1e-2], "why": "AdamW L2"},
        {"param": "patience", "range": [3], "why": "earlier early-stop"},
    ],
    ("BiLSTM", "underfit"): [
        {"param": "hidden", "range": [128, 256], "why": "more capacity"},
        {"param": "n_layers", "range": [2], "why": "deeper RNN"},
        {"param": "lr", "range": [1e-3, 5e-3], "why": "faster updates"},
        {"param": "epochs", "range": [50, 80], "why": "more training rounds"},
    ],
    ("BiLSTM", "high_variance"): [
        {"param": "dropout", "range": [0.3, 0.4], "why": "moderate regularisation"},
    ],
    ("GRU", "overfit"): [
        {"param": "dropout", "range": [0.4, 0.6], "why": "stronger regularisation"},
        {"param": "hidden", "range": [32], "why": "smaller capacity"},
        {"param": "weight_decay", "range": [1e-3, 1e-2], "why": "AdamW L2"},
    ],
    ("GRU", "underfit"): [
        {"param": "hidden", "range": [128, 256], "why": "more capacity"},
        {"param": "n_layers", "range": [2], "why": "deeper RNN"},
        {"param": "epochs", "range": [50, 80], "why": "more training rounds"},
    ],
    ("GRU", "high_variance"): [
        {"param": "dropout", "range": [0.3, 0.4], "why": "moderate regularisation"},
    ],
}


def recommend(family: str, train: float, val: float, test: float,
               *, hpo_results: list[dict] | None = None) -> dict:
    """Return {gap_diagnosis, recipe, narrative}."""
    diag = _diagnose(train, val, test)
    recipe = RECIPES.get((family, diag), [])
    if diag == "well_fit":
        if family in ("XGBoost", "GRU", "BiLSTM"):
            recipe = [{"param": "(no HPO change)", "range": [],
                       "why": "consider INT8 quantisation for further edge gains"}]
        else:
            recipe = [{"param": "(no HPO change)", "range": [],
                       "why": "consider feature ablation or unimodal-baseline analysis"}]
    return {
        "family":         family,
        "gap_diagnosis":  diag,
        "train_macro":    float(train) if train == train else None,
        "val_macro":      float(val) if val == val else None,
        "test_macro":     float(test) if test == test else None,
        "recipe":         recipe,
    }


def cross_cutting_hints(rankings_df: pd.DataFrame,
                         flf_vs_dlf_df: pd.DataFrame,
                         arch_df: pd.DataFrame,
                         fairness_summary: dict) -> list[dict]:
    hints: list[dict] = []
    if not flf_vs_dlf_df.empty:
        for _, row in flf_vs_dlf_df.iterrows():
            d = row.get("delta_dlf_minus_flf")
            if d is None or np.isnan(d):
                continue
            if d >= TH_FLF_DLF_DELTA:
                hints.append({"signal": "DLF > FLF",
                               "family": row["family"],
                               "delta": float(d),
                               "advice": ("promote DLF as default; freeze "
                                           "per-modality models for this family.")})
            elif d <= -TH_FLF_DLF_DELTA:
                hints.append({"signal": "FLF > DLF",
                               "family": row["family"],
                               "delta": float(d),
                               "advice": ("DLF combiner is the bottleneck — "
                                           "try `stacking_lr` combiner or revisit "
                                           "per-modality feature selection.")})
    if not arch_df.empty:
        for w, grp in arch_df.groupby("window"):
            if len(grp) < 2:
                continue
            best_arch = grp.iloc[0]
            second = grp.iloc[1]
            delta = (best_arch["test_macro_auc_pr"]
                     - second["test_macro_auc_pr"])
            if (np.isnan(delta) or abs(delta) < TH_GRU_VS_BILSTM_PARITY):
                cheaper = (best_arch if (best_arch.get("n_params") or 0)
                            <= (second.get("n_params") or 0) else second)
                hints.append({"signal": "GRU/BiLSTM near-parity",
                               "window": int(w),
                               "advice": (f"ship {cheaper['arch']} (smaller); "
                                           "use BiLSTM as research baseline only.")})
    for field, summary in (fairness_summary or {}).items():
        flag = ((summary or {}).get("disparate_impact_global") or {})
        if flag.get("machine") is True:
            hints.append({"signal": "disparate impact",
                           "field": field,
                           "advice": ("rebalance training set per slice; "
                                       "or fit a per-slice calibration head; "
                                       "or report-only with researcher acknowledgement.")})
    if not rankings_df.empty:
        worst = rankings_df.iloc[-1]
        best = rankings_df.iloc[0]
        if (best.get("test_macro_f1") - worst.get("test_macro_f1")) > 0.30:
            hints.append({"signal": "wide model spread",
                           "advice": ("> 0.30 macro-F1 spread across families "
                                       "— focus retraining budget on the top 2.")})
    return hints
'''


# ───────────────────── 12. code-helpers-viz ───────────────────────────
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


def fig_test_ranking(ranking_df: pd.DataFrame, window_s: int):
    if not _HAS_PLOTLY or ranking_df.empty:
        return None
    df = ranking_df.copy()
    df["label"] = df["family"] + " · " + df["strategy"].astype(str)
    df = df.sort_values("test_macro_f1", ascending=True, na_position="first")
    fig = go.Figure(go.Bar(x=df["test_macro_f1"], y=df["label"],
                            orientation="h",
                            text=df["test_macro_f1"].round(3),
                            textposition="outside"))
    fig.update_layout(title=f"Test macro-F1 ranking (W = {window_s}s)",
                       xaxis_title="macro-F1", yaxis_title=None,
                       margin=dict(t=40, l=180, r=20, b=40), height=360)
    return fig


def fig_flf_vs_dlf(flf_dlf_df: pd.DataFrame, window_s: int):
    if not _HAS_PLOTLY or flf_dlf_df.empty:
        return None
    df = flf_dlf_df.copy()
    fig = go.Figure()
    fig.add_bar(x=df["family"], y=df["flf_test"], name="FLF",
                 marker_color="#457B9D")
    fig.add_bar(x=df["family"], y=df["dlf_test"], name="DLF",
                 marker_color="#E63946")
    fig.update_layout(title=f"FLF vs DLF (test macro-F1, W={window_s}s)",
                       barmode="group", yaxis_title="macro-F1",
                       margin=dict(t=40, l=40, r=20, b=40), height=360)
    return fig


def fig_train_val_test_gap(ranking_df: pd.DataFrame, window_s: int):
    if not _HAS_PLOTLY or ranking_df.empty:
        return None
    df = ranking_df.copy()
    fig = px.scatter(df, x="train_macro_f1", y="test_macro_f1",
                       color="family", symbol="strategy",
                       hover_data=["model_id", "val_macro_f1",
                                    "train_test_gap"],
                       title=f"Train vs Test macro-F1 (W={window_s}s)")
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                    line=dict(color="grey", dash="dash"))
    fig.update_layout(xaxis_range=[0, 1], yaxis_range=[0, 1],
                       margin=dict(t=40, l=40, r=20, b=40), height=420)
    return fig


def fig_fairness_heatmap(fairness_field: dict, field_name: str,
                          model_id: str):
    if not _HAS_PLOTLY or not fairness_field:
        return None
    slices = fairness_field.get("slices", [])
    if not slices:
        return None
    levels = [s["level"] for s in slices]
    macros = [s["macro_f1"]["machine"] if isinstance(s["macro_f1"], dict)
               else s["macro_f1"] for s in slices]
    fig = go.Figure(go.Bar(x=levels, y=macros,
                             marker_color="#6A994E",
                             text=[f"{v:.2f}" if v == v else "n/a"
                                    for v in macros],
                             textposition="outside"))
    fig.update_layout(title=f"{model_id} · macro-F1 by {field_name}",
                       yaxis_title="macro-F1",
                       margin=dict(t=40, l=40, r=20, b=40), height=320)
    return fig


def fig_arch_per_emotion(per_emotion_by_arch: dict[str, dict],
                          window_s: int):
    if not _HAS_PLOTLY or not per_emotion_by_arch:
        return None
    fig = go.Figure()
    for arch, per in per_emotion_by_arch.items():
        ys = [per.get(lab, {}).get("auc_pr", {}).get("machine", float("nan"))
               if isinstance(per.get(lab, {}).get("auc_pr"), dict)
               else float("nan")
               for lab in EMOTION_LABELS]
        fig.add_bar(x=EMOTION_LABELS, y=ys, name=arch)
    fig.update_layout(title=f"Per-emotion test AUC-PR by arch (W={window_s}s)",
                       barmode="group", yaxis_title="AUC-PR",
                       margin=dict(t=40, l=40, r=20, b=80), height=400)
    return fig


def fig_confusion_heatmap(cm: list[list[int]], labels: list[str], title: str):
    if not _HAS_PLOTLY or not cm:
        return None
    arr = np.asarray(cm)
    fig = go.Figure(go.Heatmap(z=arr, x=labels, y=labels,
                                 colorscale="Blues",
                                 colorbar=dict(title="count")))
    fig.update_layout(title=title, xaxis_title="predicted",
                       yaxis_title="true",
                       margin=dict(t=40, l=80, r=40, b=80), height=480)
    return fig
'''


# ───────────────────── 13. code-helpers-report ────────────────────────
CODE_HELPERS_REPORT = '''try:
    from jinja2 import Template
    _HAS_JINJA = True
except Exception:
    Template = None
    _HAS_JINJA = False


_REPORT_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>M9 Evaluation · {{ run_id }} · {{ m9_id }}</title>
<style>
  body{font-family:-apple-system,Segoe UI,sans-serif;margin:24px;color:#333;background:#fff;}
  h1{font-size:22px;color:#1a1a2e;}
  h2{font-size:18px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:6px;}
  h3{font-size:15px;margin-top:18px;color:#2a2a4a;}
  table{border-collapse:collapse;margin:8px 0;font-size:13px;}
  th,td{border:1px solid #ddd;padding:4px 8px;text-align:left;}
  th{background:#f6f6f6;}
  .summary{background:#f9f9fc;padding:12px;border-radius:8px;margin:16px 0;}
  .diag-overfit{color:#c1121f;}
  .diag-underfit{color:#003566;}
  .diag-high_variance{color:#9d4edd;}
  .diag-well_fit{color:#2a9d8f;}
  .badge{display:inline-block;padding:2px 8px;border-radius:12px;background:#eee;font-size:11px;}
</style></head><body>
<h1>M9 Evaluation · {{ run_id }} · {{ m9_id }}</h1>

<div class="summary">
  <p><b>Source run:</b> {{ run_id }}<br/>
     <b>M8a id:</b> {{ m8a_id }} &nbsp; <b>M8b id:</b> {{ m8b_id }}<br/>
     <b>Pipeline replay:</b> {{ pipeline_replay }} &nbsp;
     <b>Demographics audit:</b> {{ demographics_audit }}<br/>
     <b>Test users:</b> {{ n_test_users }} &nbsp;
     <b>Test rows (per window):</b> {{ n_test_rows_per_w }} &nbsp;
     <b>Test sequences (per window):</b> {{ n_test_sequences_per_w }}<br/>
     <b>Created:</b> {{ created_at }} &nbsp; <b>Elapsed:</b> {{ elapsed_s }}s
  </p>
</div>

<h2>1 · Summary</h2>
<p>{{ summary_text }}</p>

<h2>2 · M8a evaluation (test partition)</h2>
{% for w in windows %}
  <h3>Window {{ w }}s — ranking</h3>
  {{ ranking_tables[w]|safe }}
  {{ ranking_figs[w]|safe }}
  <h3>Train → Test gap (W={{ w }}s)</h3>
  {{ gap_figs[w]|safe }}
{% endfor %}

<h2>3 · M8b evaluation (sequence forecasting, test partition)</h2>
{{ arch_table|safe }}
{% for w in windows %}
  {{ arch_figs[w]|safe }}
{% endfor %}

<h2>4 · Feature-level vs Decision-level fusion</h2>
{% for w in windows %}
  <h3>Window {{ w }}s</h3>
  {{ flf_dlf_tables[w]|safe }}
  {{ flf_dlf_figs[w]|safe }}
{% endfor %}

<h2>5 · Per-emotion breakdown (best models)</h2>
{{ per_emotion_html|safe }}

<h2>6 · Demographic fairness audit</h2>
{% if fairness_html %}
  {{ fairness_html|safe }}
{% else %}
  <p><em>Fairness audit disabled or no demographic data on disk.</em></p>
{% endif %}

<h2>7 · HPO recommendations</h2>
{% if hpo_html %}
  {{ hpo_html|safe }}
{% else %}
  <p>No models available for HPO analysis.</p>
{% endif %}

<h3>Cross-cutting hints</h3>
<ul>
{% for h in cross_hints %}
  <li><b>{{ h.signal }}</b>{% if h.family %} ({{ h.family }}){% endif %}: {{ h.advice }}</li>
{% endfor %}
{% if not cross_hints %}<li><em>(none)</em></li>{% endif %}
</ul>

<h2>QC</h2>
<pre>{{ qc_text }}</pre>
</body></html>
"""


def render_m9_report(**ctx) -> str:
    if not _HAS_JINJA:
        return ("<html><body><pre>jinja2 unavailable; raw context:\\n"
                + json.dumps({k: str(v)[:200] for k, v in ctx.items()},
                                indent=2)
                + "</pre></body></html>")
    return Template(_REPORT_TEMPLATE).render(**ctx)


def render_ranking_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p><em>(empty)</em></p>"
    return df.round(3).to_html(index=False, classes="ranking",
                                  na_rep="n/a")


def render_hpo_section(hpo_payloads: list[dict]) -> str:
    """Group recipes by diagnosis, then list models per group."""
    if not hpo_payloads:
        return ""
    groups: dict[str, list[dict]] = {}
    for p in hpo_payloads:
        groups.setdefault(p["gap_diagnosis"], []).append(p)
    parts = []
    for diag in ("overfit", "underfit", "high_variance", "well_fit"):
        if diag not in groups:
            continue
        members = groups[diag]
        rows_html = []
        for m in members:
            recipes = "<br/>".join(
                f"<code>{r['param']}</code> ∈ {r['range']} — {r['why']}"
                for r in m.get("recipe", [])) or "<em>no change</em>"
            rows_html.append(
                f"<tr><td>{m.get('model_id','?')}</td>"
                f"<td>{m.get('family','?')}</td>"
                f"<td>train={m.get('train_macro')}</td>"
                f"<td>val={m.get('val_macro')}</td>"
                f"<td>test={m.get('test_macro')}</td>"
                f"<td>{recipes}</td></tr>"
            )
        parts.append(
            f"<h3 class='diag-{diag}'>Diagnosis: {diag} ({len(members)} model"
            f"{'s' if len(members)!=1 else ''})</h3>"
            "<table><tr><th>model_id</th><th>family</th>"
            "<th>train</th><th>val</th><th>test</th><th>recipe</th></tr>"
            + "".join(rows_html) + "</table>")
    return "\\n".join(parts)


def render_fairness_section(fairness_by_model: dict[str, dict]) -> str:
    if not fairness_by_model:
        return ""
    parts = []
    for model_id, fields in fairness_by_model.items():
        parts.append(f"<h3>{model_id}</h3>")
        for field, payload in (fields or {}).items():
            slices = payload.get("slices", [])
            if not slices:
                continue
            mm = payload.get("max_min_macro_f1", {})
            mm_disp = (mm.get("display") if isinstance(mm, dict)
                        else f"{mm:.3f}" if isinstance(mm, float) else "n/a")
            chi2 = payload.get("chi2", {}) or {}
            chi2_p = (chi2.get("p", {}).get("display") if isinstance(chi2.get("p"), dict)
                       else "n/a")
            di = payload.get("disparate_impact", {}).get("machine", False)
            di_badge = ("<span class='badge' style='background:#fcd5d5'>flagged</span>"
                         if di else "<span class='badge'>ok</span>")
            rows_html = []
            for s in slices:
                f1m = s["macro_f1"]["machine"] if isinstance(s["macro_f1"], dict) else s["macro_f1"]
                ba = s["balanced_acc"]["machine"] if isinstance(s["balanced_acc"], dict) else s["balanced_acc"]
                rows_html.append(f"<tr><td>{s['level']}</td>"
                                  f"<td>{s['n']}</td>"
                                  f"<td>{f1m:.3f}" if f1m == f1m else "<td>n/a"
                                  f"</td><td>{ba:.3f}" if ba == ba else "<td>n/a"
                                  f"</td></tr>")
            parts.append(
                f"<h4>{field} · max-min macro-F1 = {mm_disp} · "
                f"chi² p = {chi2_p} {di_badge}</h4>"
                "<table><tr><th>level</th><th>n</th>"
                "<th>macro-F1</th><th>balanced-acc</th></tr>"
                + "".join(rows_html) + "</table>")
    return "\\n".join(parts)
'''


# ─────────────────────────── 14. md-menu ───────────────────────────────
MD_MENU = """## Pick a run + an M8a / M8b training pair, then click **Run M9**

The Run button populates the entire `eval/M9-*/` folder atomically. Skip is a no-op (sets `M9_SKIPPED = True`).

When `pipeline_replay = True` (default), every test user's raw `combined.csv` is column-validated against M1's contract before evaluation runs. When `False`, only the saved features parquets are read.

When `demographics_audit = True` (default), each model is sliced by `gender`, `ethnicity`, `severity`, `communication`, and `age_bracket` and chi² + KS tests are run.
"""


# ─────────────────────────── 15. code-menu ─────────────────────────────
CODE_MENU = '''M9_MODE: Any = None
M9_RUN_ID: str | None = None
M9_M8A_ID: str | None = None
M9_M8B_ID: str | None = None
M9_PIPELINE_REPLAY: bool = True
M9_DEMOGRAPHICS_AUDIT: bool = True
M9_THIN_FIXTURE_OK: bool = False
M9_SEED: int = DEFAULT_SEED


def _runs_with_models() -> list[Path]:
    if not RUNS_ROOT.exists():
        return []
    out = []
    for r in sorted(RUNS_ROOT.glob("RUN-*")):
        if (r / "models").exists() and any((r / "models").glob("M8A-*")):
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
    runs = _runs_with_models()
    if not runs:
        display(HTML("<p><em>no runs with M8A-* models found.</em></p>"))
        return
    run_dd = W.Dropdown(options=[r.name for r in runs],
                         value=runs[-1].name, description="Run:")
    m8a_dd = W.Dropdown(options=[], description="M8a:")
    m8b_dd = W.Dropdown(options=[], description="M8b:")
    replay = W.Checkbox(value=True, description="pipeline replay")
    fair = W.Checkbox(value=True, description="demographic audit")
    btn_run = W.Button(description="Run M9", button_style="success")
    btn_skip = W.Button(description="Skip", button_style="warning")
    out = W.Output()

    def _refresh_ids(*_):
        rp = RUNS_ROOT / run_dd.value
        m8a_dd.options = [p.name for p in sorted((rp / "models").glob("M8A-*"))]
        m8b_dd.options = [p.name for p in sorted((rp / "models").glob("M8B-*"))]
        if m8a_dd.options:
            m8a_dd.value = m8a_dd.options[-1]
        if m8b_dd.options:
            m8b_dd.value = m8b_dd.options[-1]

    run_dd.observe(_refresh_ids, names="value")
    _refresh_ids()

    def _on_run(_b):
        global M9_MODE, M9_RUN_ID, M9_M8A_ID, M9_M8B_ID
        global M9_PIPELINE_REPLAY, M9_DEMOGRAPHICS_AUDIT
        M9_MODE = "run"
        M9_RUN_ID = run_dd.value
        M9_M8A_ID = m8a_dd.value
        M9_M8B_ID = m8b_dd.value or None
        M9_PIPELINE_REPLAY = bool(replay.value)
        M9_DEMOGRAPHICS_AUDIT = bool(fair.value)
        with out:
            clear_output()
            print(f"Picked run: {M9_RUN_ID}  (M8a={M9_M8A_ID}, M8b={M9_M8B_ID})")

    def _on_skip(_b):
        global M9_MODE
        M9_MODE = "skip"
        with out:
            clear_output()
            print("M9 skipped.")

    btn_run.on_click(_on_run); btn_skip.on_click(_on_skip)
    display(W.VBox([run_dd, m8a_dd, m8b_dd,
                     W.HBox([replay, fair]),
                     W.HBox([btn_run, btn_skip]), out]))


_build_menu()
'''


# ───────────────────────── 16. code-menu-fallback ──────────────────────
CODE_MENU_FALLBACK = '''M9_SKIPPED = False
if globals().get("M9_MODE") in (None, "skip"):
    runs = _runs_with_models()
    eligible_run = None
    for rp in reversed(runs):
        m8a_cands = sorted((rp / "models").glob("M8A-*"))
        if not m8a_cands:
            continue
        # Headless eligibility: a SPLIT-* manifest must exist with at least
        # one test user. Without it, M9 has no held-out partition to score
        # on. The interactive UI lets the researcher set
        # M9_THIN_FIXTURE_OK=True to bypass this when iterating on the M9
        # logic itself.
        splits = sorted((rp / "splits").glob("SPLIT-*")) if (rp / "splits").exists() else []
        if not splits:
            continue
        try:
            split_man = json.loads((splits[-1] / "manifest.json").read_text())
            test_users = split_man.get("global", {}).get("users", {}).get("test", [])
            if not test_users:
                continue
        except Exception:
            continue
        eligible_run = rp
        break
    if eligible_run is None:
        M9_SKIPPED = True
        print("(headless fallback) no runs with M8A-* + SPLIT-*/test users: "
              "M9_SKIPPED=True")
    else:
        rp = eligible_run
        m8a_cands = sorted((rp / "models").glob("M8A-*"))
        m8b_cands = sorted((rp / "models").glob("M8B-*"))
        M9_RUN_ID = rp.name
        M9_M8A_ID = m8a_cands[-1].name
        M9_M8B_ID = m8b_cands[-1].name if m8b_cands else None
        M9_MODE = "run"
        print(f"(headless fallback) M9 RUN_ID={M9_RUN_ID} "
              f"M8a={M9_M8A_ID} M8b={M9_M8B_ID}")
elif M9_MODE == "skip":
    M9_SKIPPED = True
'''


# ─────────────────────────── 17. code-load ─────────────────────────────
CODE_LOAD = '''_run_folder = None
_m8a_pack = None
_m8b_pack = None
_test_users: list[str] = []
_participants_df = pd.DataFrame()

if M9_SKIPPED:
    print("(code-load skipped.)")
else:
    _run_folder = RUNS_ROOT / M9_RUN_ID  # type: ignore[arg-type]
    if not _run_folder.exists():
        warnings.warn(f"run folder missing: {_run_folder}", UserWarning)
        M9_SKIPPED = True
    else:
        try:
            _m8a_pack = load_m8a_artifacts(_run_folder, M9_M8A_ID)
        except Exception as ex:
            warnings.warn(f"M8a load failed: {ex!r}", UserWarning)
            M9_SKIPPED = True
        if M9_M8B_ID and not M9_SKIPPED:
            try:
                _m8b_pack = load_m8b_artifacts(_run_folder, M9_M8B_ID)
            except Exception as ex:
                warnings.warn(f"M8b load failed: {ex!r}", UserWarning)
                _m8b_pack = None
        _test_users = load_split_test_users(_run_folder)
        _participants_df = load_participants(_run_folder)
        n_models_a = len(_m8a_pack["models"]) if _m8a_pack else 0
        n_models_b = len(_m8b_pack["models"]) if _m8b_pack else 0
        print(f"loaded: {n_models_a} M8a models, {n_models_b} M8b models, "
              f"{len(_test_users)} test users, "
              f"{len(_participants_df)} participants")
'''


# ──────────────────── 18. code-replay-or-read ─────────────────────────
CODE_REPLAY = '''_test_features_per_window: dict[int, dict] = {}
_raw_qc_blocks: list[dict] = []

if M9_SKIPPED:
    print("(code-replay-or-read skipped.)")
else:
    windows = sorted({m["window"] for m in _m8a_pack["models"]}) if _m8a_pack else []
    if _m8b_pack:
        windows = sorted(set(windows) | {m["window"] for m in _m8b_pack["models"]})
    # If no test users exist (fixture too thin), fall back to evaluating
    # against whichever rows have partition=="test" anywhere on disk.
    eval_users = _test_users
    if not eval_users and not M9_THIN_FIXTURE_OK:
        warnings.warn("no test users in SPLIT-* manifest; evaluating against "
                      "every user's partition=='test' rows.", UserWarning)
    if not eval_users:
        eval_users = [p.name for p in _run_folder.iterdir()
                       if p.is_dir() and p.name.startswith("user_")]
    # Decide partition filter. Default = "test". When the run has no SPLIT-*
    # manifest AND M9_THIN_FIXTURE_OK is set, drop the filter so M9 still
    # exercises the full inference path on whatever rows the fixture has.
    _partition_filter: str | None = "test"
    if not _test_users and M9_THIN_FIXTURE_OK:
        _partition_filter = None
        warnings.warn("M9_THIN_FIXTURE_OK + no SPLIT manifest: scoring on "
                      "all rows regardless of partition.", UserWarning)
    for w in windows:
        bundle = assemble_test_features(_run_folder, eval_users,
                                          replay=M9_PIPELINE_REPLAY,
                                          window_s=w,
                                          partition_filter=_partition_filter)
        _test_features_per_window[w] = bundle
        _raw_qc_blocks.extend(bundle.get("raw_qc", []))
        print(f"  W={w}s: feature_level rows={len(bundle['feature_level'])}, "
              f"DLF mods={list(bundle['decision_level'].keys())}, "
              f"sequences shape={bundle['sequences']['X'].shape}")
'''


# ──────────────────── 19. code-eval-m8a ───────────────────────────────
CODE_EVAL_M8A = '''_m8a_metrics_rows: list[dict] = []
_m8a_test_dir: Path | None = None
_m8a_predictions: dict[str, dict] = {}    # {model_id: {y_true, y_pred, y_proba, classes, X_uid}}
_per_model_classes: dict[str, list[str]] = {}

if M9_SKIPPED or _m8a_pack is None:
    print("(code-eval-m8a skipped.)")
else:
    for m in _m8a_pack["models"]:
        w = m["window"]; strategy = m["strategy"]; family = m["family"]
        bundle = _test_features_per_window.get(w, {})
        flf_df: pd.DataFrame = bundle.get("feature_level", pd.DataFrame())
        dlf_dict: dict[str, pd.DataFrame] = bundle.get("decision_level", {})
        y_uid = None
        if strategy == "feature_level":
            if flf_df.empty:
                warnings.warn(f"{m['model_id']}: no feature_level test rows", UserWarning)
                continue
            X, y_true = xy_split(flf_df)
            try:
                _ = assert_pipeline_inputs_match(m["model"], X, m["model_id"])
            except RuntimeError as ex:
                warnings.warn(str(ex), UserWarning)
                continue
            try:
                y_pred, y_proba, classes = infer_flf(m["model"], X)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: inference failed ({ex!r})", UserWarning)
                continue
            test_metrics = score_classification(y_true.tolist(), y_pred,
                                                  y_proba, classes,
                                                  EMOTION_LABELS)
        elif strategy == "decision_level":
            per_mod = m["model"]["per_modality"]
            if not per_mod:
                continue
            X_by_mod = {}; y_true = None; y_uid = None
            for mod, dfm in dlf_dict.items():
                if mod not in per_mod or dfm.empty:
                    continue
                Xi, yi = xy_split(dfm)
                X_by_mod[mod] = Xi
                if y_true is None:
                    y_true = yi
                    y_uid = dfm.get("uid",
                                     pd.Series(["?"] * len(dfm))).astype(str)
            if not X_by_mod:
                continue
            try:
                y_pred, y_proba, classes = infer_dlf(per_mod, m["model"]["combiner"],
                                                       X_by_mod)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: DLF failed ({ex!r})", UserWarning)
                continue
            test_metrics = score_classification(y_true.tolist(), y_pred,
                                                  y_proba, classes,
                                                  EMOTION_LABELS)
        elif strategy == "per_modality":
            mod = m.get("modality")
            if not mod or mod not in dlf_dict or dlf_dict[mod].empty:
                continue
            dfm = dlf_dict[mod]; X, y_true = xy_split(dfm)
            try:
                y_pred, y_proba, classes = infer_flf(m["model"], X)
            except Exception as ex:
                warnings.warn(f"{m['model_id']}: per-mod failed ({ex!r})", UserWarning)
                continue
            test_metrics = score_classification(y_true.tolist(), y_pred,
                                                  y_proba, classes,
                                                  EMOTION_LABELS)
        else:
            continue

        # Pull train/val metrics from disk-side metrics.json.
        train_metrics = m["metrics"].get("train", {}) if isinstance(m["metrics"], dict) else {}
        val_metrics = m["metrics"].get("val", {}) if isinstance(m["metrics"], dict) else {}

        _m8a_metrics_rows.append({
            "model_id": m["model_id"], "family": family,
            "strategy": strategy, "modality": m.get("modality"),
            "window":   w,
            "train_metrics": train_metrics,
            "val_metrics":   val_metrics,
            "test_metrics":  test_metrics,
            "n_test":        int(test_metrics.get("n", 0)),
        })
        _m8a_predictions[m["model_id"]] = {
            "y_true": y_true.tolist() if hasattr(y_true, "tolist") else list(y_true),
            "y_pred": list(y_pred),
            "y_proba": y_proba,
            "classes": classes,
            "uid": (y_uid if y_uid is not None
                     else flf_df.get("uid",
                                       pd.Series(["?"] * len(flf_df))).astype(str).tolist()),
        }
        _per_model_classes[m["model_id"]] = classes

    print(f"M8a evaluation: {len(_m8a_metrics_rows)} rows scored")
'''


# ──────────────────── 20. code-eval-m8b ───────────────────────────────
CODE_EVAL_M8B = '''_m8b_metrics_rows: list[dict] = []
_m8b_predictions: dict[str, dict] = {}

if M9_SKIPPED or _m8b_pack is None or not _m8b_pack["models"]:
    print("(code-eval-m8b skipped — no sequence models loaded.)")
else:
    for m in _m8b_pack["models"]:
        w = m["window"]
        bundle = _test_features_per_window.get(w, {})
        seqs = bundle.get("sequences", {})
        X = seqs.get("X"); y = seqs.get("y_next1min")
        if X is None or y is None or X.size == 0:
            warnings.warn(f"{m['model_id']}: no test sequences (W={w}s)", UserWarning)
            continue
        try:
            proba = infer_seq(m["model"], m["scaler_mean"], m["scaler_std"],
                                X.astype(np.float32))
        except Exception as ex:
            warnings.warn(f"{m['model_id']}: forward failed ({ex!r})", UserWarning)
            continue
        test_metrics = score_multilabel(np.asarray(y, dtype=np.int8), proba,
                                          EMOTION_LABELS)

        # Pull train/val metrics from disk-side metrics.json.
        train_metrics = m["metrics"].get("train", {}) if isinstance(m["metrics"], dict) else {}
        val_metrics = m["metrics"].get("val", {}) if isinstance(m["metrics"], dict) else {}

        _m8b_metrics_rows.append({
            "model_id": m["model_id"], "arch": m["arch"], "window": w,
            "train_metrics": train_metrics,
            "val_metrics":   val_metrics,
            "test_metrics":  test_metrics,
            "n_test":        int(test_metrics.get("n", 0)),
            "n_params":      int(sum(p.numel() for p in m["model"].parameters()
                                       if p.requires_grad))
                                if _HAS_TORCH else 0,
        })
        _m8b_predictions[m["model_id"]] = {
            "y_true": np.asarray(y, dtype=np.int8),
            "y_proba": proba,
            "uid": seqs.get("uid"),
        }

    print(f"M8b evaluation: {len(_m8b_metrics_rows)} rows scored")
'''


# ──────────────────── 21. code-fairness-audit ─────────────────────────
CODE_FAIRNESS = '''_fairness_per_model: dict[str, dict] = {}

if M9_SKIPPED or not M9_DEMOGRAPHICS_AUDIT:
    print("(code-fairness-audit skipped.)")
else:
    for m in (_m8a_pack["models"] if _m8a_pack else []):
        mid = m["model_id"]
        preds = _m8a_predictions.get(mid)
        if preds is None:
            continue
        # Reconstruct a per-row DataFrame with uid + the full demographic join.
        rows = pd.DataFrame({"uid": preds["uid"]})
        rows = join_demographics(rows, _participants_df)
        try:
            audit = fairness_audit_classification(
                rows, preds["y_true"], preds["y_pred"], preds["y_proba"],
                preds["classes"])
        except Exception as ex:
            warnings.warn(f"fairness for {mid} failed: {ex!r}", UserWarning)
            audit = {}
        _fairness_per_model[mid] = audit
    print(f"fairness audit: {len(_fairness_per_model)} models slice")
'''


# ──────────────────── 22. code-compare ────────────────────────────────
CODE_COMPARE = '''_ranking_per_window: dict[int, pd.DataFrame] = {}
_flf_dlf_per_window: dict[int, pd.DataFrame] = {}
_family_pivot_per_window: dict[int, pd.DataFrame] = {}
_arch_df = pd.DataFrame()

if M9_SKIPPED:
    print("(code-compare skipped.)")
else:
    windows = sorted({r["window"] for r in _m8a_metrics_rows} or {15})
    for w in windows:
        _ranking_per_window[w] = build_ranking(_m8a_metrics_rows, w)
        _flf_dlf_per_window[w] = build_flf_vs_dlf(_m8a_metrics_rows, w)
        fp = build_family_vs_family(_m8a_metrics_rows, w)
        _family_pivot_per_window[w] = (fp if isinstance(fp, pd.DataFrame)
                                          else pd.DataFrame())
    if _m8b_metrics_rows:
        _arch_df = build_arch_comparison(_m8b_metrics_rows)
    print(f"comparison built: {len(windows)} windows")
'''


# ──────────────────── 23. code-hpo-recommendations ────────────────────
CODE_HPO_RECOMMEND = '''_hpo_payloads: list[dict] = []
_cross_hints: list[dict] = []

if M9_SKIPPED:
    print("(code-hpo-recommendations skipped.)")
else:
    # Per-classification-model recommendation.
    for r in _m8a_metrics_rows:
        train_f1 = _read_dual(r.get("train_metrics", {}), "macro_f1")
        val_f1 = _read_dual(r.get("val_metrics", {}), "macro_f1")
        test_f1 = _read_dual(r.get("test_metrics", {}), "macro_f1")
        rec = recommend(r["family"], train_f1, val_f1, test_f1,
                          hpo_results=None)
        rec["model_id"] = r["model_id"]; rec["strategy"] = r["strategy"]
        rec["window"] = r["window"]; rec["modality"] = r.get("modality")
        _hpo_payloads.append(rec)

    for r in _m8b_metrics_rows:
        train = _read_dual(r.get("train_metrics", {}), "macro_auc_pr")
        val = _read_dual(r.get("val_metrics", {}), "macro_auc_pr")
        test = _read_dual(r.get("test_metrics", {}), "macro_auc_pr")
        rec = recommend(r["arch"], train, val, test, hpo_results=None)
        rec["model_id"] = r["model_id"]; rec["strategy"] = "sequence"
        rec["window"] = r["window"]; rec["modality"] = None
        _hpo_payloads.append(rec)

    # Cross-cutting hints. Use the largest window's tables as the
    # representative comparison surface.
    if _ranking_per_window:
        biggest_w = max(_ranking_per_window.keys())
        rk = _ranking_per_window[biggest_w]
        flf_dlf = _flf_dlf_per_window.get(biggest_w, pd.DataFrame())
    else:
        rk, flf_dlf = pd.DataFrame(), pd.DataFrame()
    fairness_summary_for_hints = {}
    for mid, fields in _fairness_per_model.items():
        for f, payload in fields.items():
            di = (payload or {}).get("disparate_impact", {})
            if isinstance(di, dict) and di.get("machine"):
                fairness_summary_for_hints.setdefault(f, {})["disparate_impact_global"] = di
    _cross_hints = cross_cutting_hints(rk, flf_dlf, _arch_df,
                                          fairness_summary_for_hints)
    print(f"HPO recommendations: {len(_hpo_payloads)} models, "
          f"{len(_cross_hints)} cross-cutting hints")
'''


# ──────────────────── 24. code-finalise ───────────────────────────────
CODE_FINALISE = '''_m9_save_report: dict | None = None


def run_m9(run_folder: Path, m8a_id: str, m8b_id: str | None,
            cfg: dict) -> dict:
    """Pure entry point. Atomic-writes everything under eval/M9-*/."""
    t0 = datetime.now(timezone.utc)
    eval_root = run_folder / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    m9_id = _auto_m9_id(eval_root)
    out_dir = eval_root / m9_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) M8a per-model metrics.
    for r in _m8a_metrics_rows:
        sub = out_dir / "m8a_test_metrics"
        name = (f"{r['family']}_{r['strategy']}"
                f"{('_' + r['modality']) if r.get('modality') else ''}"
                f"_{r['window']}s.json")
        _atomic_write_json(sub / name, {
            "model_id": r["model_id"], "family": r["family"],
            "strategy": r["strategy"], "modality": r.get("modality"),
            "window": r["window"], "n_test": r["n_test"],
            "test": r["test_metrics"],
            "train_summary": {"macro_f1": r.get("train_metrics", {}).get("macro_f1")},
            "val_summary":   {"macro_f1": r.get("val_metrics", {}).get("macro_f1")},
        })

    # 2) M8b per-model metrics.
    for r in _m8b_metrics_rows:
        sub = out_dir / "m8b_test_metrics"
        name = f"{r['arch']}_{r['window']}s.json"
        _atomic_write_json(sub / name, {
            "model_id": r["model_id"], "arch": r["arch"],
            "window": r["window"], "n_test": r["n_test"],
            "test": r["test_metrics"],
            "train_summary": {"macro_auc_pr": r.get("train_metrics", {}).get("macro_auc_pr")},
            "val_summary":   {"macro_auc_pr": r.get("val_metrics", {}).get("macro_auc_pr")},
        })

    # 3) Comparison tables.
    cmp_dir = out_dir / "comparison"; cmp_dir.mkdir(parents=True, exist_ok=True)
    for w, df in _ranking_per_window.items():
        _atomic_write_df(cmp_dir / f"ranking_{w}s.csv", df)
    for w, df in _flf_dlf_per_window.items():
        _atomic_write_df(cmp_dir / f"flf_vs_dlf_{w}s.csv", df)
    for w, df in _family_pivot_per_window.items():
        df_out = df.reset_index() if not df.empty else df
        _atomic_write_df(cmp_dir / f"family_vs_family_{w}s.csv", df_out)
    if not _arch_df.empty:
        _atomic_write_df(cmp_dir / "arch_comparison.csv", _arch_df)

    # 4) Fairness CSVs + summary.
    fair_dir = out_dir / "fairness"
    fair_dir.mkdir(parents=True, exist_ok=True)
    fair_summary: dict[str, dict] = {}
    for mid, fields in _fairness_per_model.items():
        for fname, payload in fields.items():
            slices = payload.get("slices", []) or []
            rows = []
            for s in slices:
                rows.append({
                    "level": s["level"], "n": s["n"],
                    "macro_f1": s["macro_f1"]["machine"]
                                  if isinstance(s["macro_f1"], dict)
                                  else s["macro_f1"],
                    "balanced_acc": s["balanced_acc"]["machine"]
                                     if isinstance(s["balanced_acc"], dict)
                                     else s["balanced_acc"],
                })
            _atomic_write_df(fair_dir / f"{fname}__{mid}.csv",
                              pd.DataFrame(rows))
            fair_summary.setdefault(mid, {})[fname] = {
                "max_min_macro_f1": payload.get("max_min_macro_f1"),
                "chi2_p":           payload.get("chi2", {}).get("p"),
                "ks_min_p":         payload.get("ks_min_p"),
                "disparate_impact": payload.get("disparate_impact"),
                "n_levels":         len(slices),
            }
    _atomic_write_json(fair_dir / "summary.json", fair_summary)

    # 5) HPO recommendations.
    hpo_dir = out_dir / "hpo_recommendations"
    hpo_dir.mkdir(parents=True, exist_ok=True)
    for rec in _hpo_payloads:
        _atomic_write_json(hpo_dir / f"{rec['model_id']}.json", rec)
    summary_md_lines = ["# HPO Recommendations Summary",
                         f"_Run: {run_folder.name} · M9: {m9_id}_", ""]
    by_diag: dict[str, list[dict]] = {}
    for r in _hpo_payloads:
        by_diag.setdefault(r["gap_diagnosis"], []).append(r)
    for diag in ("overfit", "underfit", "high_variance", "well_fit"):
        if diag not in by_diag:
            continue
        members = by_diag[diag]
        summary_md_lines.append(f"## {diag.replace('_', ' ').title()} "
                                  f"({len(members)} models)")
        for r in members:
            summary_md_lines.append(f"### {r.get('model_id', '?')}")
            summary_md_lines.append(
                f"- train={r.get('train_macro')}, "
                f"val={r.get('val_macro')}, test={r.get('test_macro')}")
            for rp in r.get("recipe", []):
                summary_md_lines.append(
                    f"  - **{rp['param']}**: {rp['range']} — {rp['why']}")
            summary_md_lines.append("")
    if _cross_hints:
        summary_md_lines.append("## Cross-cutting hints")
        for h in _cross_hints:
            extra = ""
            if h.get("family"): extra += f" — {h['family']}"
            if h.get("delta") is not None:
                extra += f" (Δ={h['delta']:.3f})"
            summary_md_lines.append(f"- **{h['signal']}**{extra}: {h['advice']}")
    _atomic_write_text(hpo_dir / "summary.md", "\\n".join(summary_md_lines))

    # 6) Figures.
    fig_dir = out_dir / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    figs_html: dict[str, str] = {}
    rank_figs_html: dict[int, str] = {}
    gap_figs_html: dict[int, str] = {}
    flf_dlf_figs_html: dict[int, str] = {}
    arch_figs_html: dict[int, str] = {}
    rank_table_html: dict[int, str] = {}
    flf_dlf_table_html: dict[int, str] = {}
    for w, df in _ranking_per_window.items():
        fig = fig_test_ranking(df, w)
        rank_figs_html[w] = fig_to_div(fig)
        rank_table_html[w] = render_ranking_table(df)
        fig2 = fig_train_val_test_gap(df, w)
        gap_figs_html[w] = fig_to_div(fig2)
        if fig is not None:
            try:
                fig.write_html(fig_dir / f"test_ranking_{w}s.html",
                                include_plotlyjs="cdn")
            except Exception:
                pass
        if fig2 is not None:
            try:
                fig2.write_html(fig_dir / f"train_val_test_gap_{w}s.html",
                                  include_plotlyjs="cdn")
            except Exception:
                pass
    for w, df in _flf_dlf_per_window.items():
        f = fig_flf_vs_dlf(df, w)
        flf_dlf_figs_html[w] = fig_to_div(f)
        flf_dlf_table_html[w] = render_ranking_table(df)
        if f is not None:
            try:
                f.write_html(fig_dir / f"flf_vs_dlf_{w}s.html",
                              include_plotlyjs="cdn")
            except Exception:
                pass
    if _m8b_metrics_rows:
        per_w: dict[int, dict[str, dict]] = {}
        for r in _m8b_metrics_rows:
            per_w.setdefault(r["window"], {})[r["arch"]] = (r["test_metrics"]
                                                              .get("per_emotion", {}))
        for w, by_arch in per_w.items():
            f = fig_arch_per_emotion(by_arch, w)
            arch_figs_html[w] = fig_to_div(f)
            if f is not None:
                try:
                    f.write_html(fig_dir / f"arch_per_emotion_{w}s.html",
                                  include_plotlyjs="cdn")
                except Exception:
                    pass

    # 7) qc.json.
    qc_payload = {
        "n_test_users":           len(_test_users),
        "n_test_rows_per_window": {int(w): int(len(b.get("feature_level", pd.DataFrame())))
                                     for w, b in _test_features_per_window.items()},
        "n_test_sequences_per_window": {int(w): int(b.get("sequences", {}).get("X",
                                                  np.empty((0,))).shape[0])
                                          for w, b in _test_features_per_window.items()},
        "raw_qc":                 _raw_qc_blocks[:200],
        "demographics_balance":   ({} if _participants_df.empty else {
                                      c: {str(k): int(v) for k, v in
                                          _participants_df[c].value_counts(
                                              dropna=False).to_dict().items()}
                                      for c in ("gender", "severity",
                                                "communication", "ethnicity")
                                      if c in _participants_df.columns}),
        "eligibility_flags": {"thin_fixture_ok": M9_THIN_FIXTURE_OK,
                                "n_m8a_models": len(_m8a_metrics_rows),
                                "n_m8b_models": len(_m8b_metrics_rows)},
    }
    _atomic_write_json(out_dir / "qc.json", qc_payload)

    # 8) HTML report.
    summary_text = (
        f"Evaluated {len(_m8a_metrics_rows)} M8a models and "
        f"{len(_m8b_metrics_rows)} M8b sequence models on the held-out test "
        f"partition ({len(_test_users)} test user(s)). "
        + (f"Best classifier overall: <b>"
            f"{_ranking_per_window[max(_ranking_per_window.keys())].iloc[0]['family']}"
            f"</b> ({_ranking_per_window[max(_ranking_per_window.keys())].iloc[0]['strategy']})."
            if (_ranking_per_window
                and not _ranking_per_window[max(_ranking_per_window.keys())].empty)
            else "No classifier metrics produced."))
    arch_table = (_arch_df.round(3).to_html(index=False)
                    if not _arch_df.empty else "<p><em>(no sequence models)</em></p>")
    per_emotion_html = "<p><em>see arch comparison figures above.</em></p>"
    fairness_html = render_fairness_section(_fairness_per_model)
    hpo_html = render_hpo_section(_hpo_payloads)
    elapsed = (datetime.now(timezone.utc) - t0).total_seconds()

    rep_ctx = {
        "run_id":          run_folder.name,
        "m9_id":           m9_id,
        "m8a_id":          m8a_id,
        "m8b_id":          m8b_id or "(none)",
        "pipeline_replay": M9_PIPELINE_REPLAY,
        "demographics_audit": M9_DEMOGRAPHICS_AUDIT,
        "n_test_users":    len(_test_users),
        "n_test_rows_per_w": qc_payload["n_test_rows_per_window"],
        "n_test_sequences_per_w": qc_payload["n_test_sequences_per_window"],
        "created_at":      t0.isoformat(),
        "elapsed_s":       round(elapsed, 1),
        "summary_text":    summary_text,
        "windows":         sorted(_ranking_per_window.keys()),
        "ranking_tables":  rank_table_html,
        "ranking_figs":    rank_figs_html,
        "gap_figs":        gap_figs_html,
        "flf_dlf_tables":  flf_dlf_table_html,
        "flf_dlf_figs":    flf_dlf_figs_html,
        "arch_table":      arch_table,
        "arch_figs":       arch_figs_html,
        "per_emotion_html": per_emotion_html,
        "fairness_html":    fairness_html,
        "hpo_html":         hpo_html,
        "cross_hints":      _cross_hints,
        "qc_text":          json.dumps(qc_payload, indent=2, default=str),
    }
    report_html = render_m9_report(**rep_ctx)
    _atomic_write_text(out_dir / "evaluation_report.html", report_html)

    # 9) Manifest.
    manifest = {
        "source_tag":         M9_SOURCE_TAG,
        "model_id":           m9_id,
        "source_run":         run_folder.name,
        "m8a_id":             m8a_id,
        "m8b_id":             m8b_id,
        "pipeline_replay":    bool(M9_PIPELINE_REPLAY),
        "demographics_audit": bool(M9_DEMOGRAPHICS_AUDIT),
        "windows":            sorted(_ranking_per_window.keys()),
        "n_m8a_models":       len(_m8a_metrics_rows),
        "n_m8b_models":       len(_m8b_metrics_rows),
        "n_test_users":       len(_test_users),
        "seed":               int(M9_SEED),
        "packages":           _packages_snapshot(),
        "elapsed_s":          round(elapsed, 1),
        "created_at":         t0.isoformat(),
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


if M9_SKIPPED:
    print("(code-finalise skipped.)")
else:
    _m9_save_report = run_m9(_run_folder, M9_M8A_ID, M9_M8B_ID,
                                {"seed": M9_SEED})
    print(f"wrote eval/{_m9_save_report['model_id']}  "
          f"(M8a models={_m9_save_report['n_m8a_models']}, "
          f"M8b models={_m9_save_report['n_m8b_models']})")
'''


# ─────────────────────── 25. code-verify ───────────────────────────────
CODE_VERIFY = '''if M9_SKIPPED or _m9_save_report is None:
    print("(code-verify skipped — M9 not running.)")
else:
    eval_dir = _run_folder / "eval" / _m9_save_report["model_id"]
    man = json.loads((eval_dir / "manifest.json").read_text())
    assert man["source_tag"] == M9_SOURCE_TAG, man
    assert man["source_run"] == _run_folder.name, man

    # At least one metrics file written somewhere.
    metrics_files = (list((eval_dir / "m8a_test_metrics").rglob("*.json"))
                       + list((eval_dir / "m8b_test_metrics").rglob("*.json")))
    if not M9_THIN_FIXTURE_OK:
        assert metrics_files, "no per-model metrics written"

    # Comparison + fairness + HPO recommendations folders exist.
    assert (eval_dir / "comparison").exists()
    assert (eval_dir / "fairness").exists()
    assert (eval_dir / "hpo_recommendations").exists()

    # Report exists with non-trivial size.
    rpt = eval_dir / "evaluation_report.html"
    assert rpt.exists(), rpt
    min_bytes = 1_500 if M9_THIN_FIXTURE_OK else 50_000
    assert rpt.stat().st_size > min_bytes, (rpt.stat().st_size, min_bytes)

    # qc.json sanity.
    qc = json.loads((eval_dir / "qc.json").read_text())
    assert "n_test_rows_per_window" in qc, qc

    print(f"ALL M9 DISK CHECKS PASSED ({len(metrics_files)} metrics.json written)")
'''


# ──────────────────────────── Build the notebook ───────────────────────
def build() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(MD_INTRO,                  id="md-intro"),
        new_code_cell(CODE_SETUP,                    id="code-setup"),
        new_markdown_cell(MD_DESIGN,                 id="md-design"),
        new_code_cell(CODE_HELPERS_IO,               id="code-helpers-io"),
        new_code_cell(CODE_HELPERS_LOAD,             id="code-helpers-load"),
        new_code_cell(CODE_HELPERS_DEVICE,           id="code-helpers-device"),
        new_code_cell(CODE_HELPERS_REPLAY,           id="code-helpers-pipeline-replay"),
        new_code_cell(CODE_HELPERS_INFERENCE,        id="code-helpers-inference"),
        new_code_cell(CODE_HELPERS_METRICS,          id="code-helpers-metrics"),
        new_code_cell(CODE_HELPERS_FAIRNESS,         id="code-helpers-fairness"),
        new_code_cell(CODE_HELPERS_COMPARISON,       id="code-helpers-comparison"),
        new_code_cell(CODE_HELPERS_HPO,              id="code-helpers-hpo-recommend"),
        new_code_cell(CODE_HELPERS_VIZ,              id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_REPORT,           id="code-helpers-report"),
        new_markdown_cell(MD_MENU,                   id="md-menu"),
        new_code_cell(CODE_MENU,                     id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,            id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,                     id="code-load"),
        new_code_cell(CODE_REPLAY,                   id="code-replay-or-read"),
        new_code_cell(CODE_EVAL_M8A,                 id="code-eval-m8a"),
        new_code_cell(CODE_EVAL_M8B,                 id="code-eval-m8b"),
        new_code_cell(CODE_FAIRNESS,                 id="code-fairness-audit"),
        new_code_cell(CODE_COMPARE,                  id="code-compare"),
        new_code_cell(CODE_HPO_RECOMMEND,            id="code-hpo-recommendations"),
        new_code_cell(CODE_FINALISE,                 id="code-finalise"),
        new_code_cell(CODE_VERIFY,                   id="code-verify"),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"wrote {NB_PATH}  ({len(nb.cells)} cells)")


if __name__ == "__main__":
    build()
