"""One-shot builder for 08_M8a_classification.ipynb.

Mirrors the M3-M7 builder pattern: nbformat one-shot write, ~26 cells.
Run:  py -3 backend/notebooks/_build_m8a_notebook.py
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "08_M8a_classification.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 08 · M8a Classification — per-window emotion / behaviour classifiers

**What M8a produces.** A per-run `models/M8A-*/` directory containing fitted classifiers plus ONNX edge-exports ready for mobile inference, a `comparison_report.html` that ranks every family × strategy × window combination, per-family feature importance, and a size/latency table for the deployable artifacts.

**Inputs (read-only from M7):** `features/FE-*/fusion/feature_level_<W>s.parquet` for feature-level fusion, `features/FE-*/fusion/decision_level_inputs_<W>s/<modality>.parquet` for decision-level fusion and per-modality baselines. Partition (`train/val/test`) is inherited from M7's `partition` column, which in turn inherits from the M4 SPLIT-* manifest when available.

**Model menu (8 families).** Supervised: Decision Tree, Random Forest, SVM, Logistic Regression, XGBoost. Unsupervised: KMeans + GMM (cluster-then-majority-label) and Isolation Forest One-vs-Rest (13 per-class anomaly detectors, argmax of `decision_function`).

**Three training strategies per family.** Feature-level fusion (one model on the concatenated vector), decision-level fusion (per-modality models + soft-vote combiner, stacking-LR optional), per-modality baselines (reported standalone).

**Class-imbalance handling — SMOTE is a first-class module.** `code-helpers-smote` exposes a `SmoteConfig` dataclass and a leakage-safe `resample_training_set()` helper supporting SMOTE / BorderlineSMOTE / ADASYN / RandomOverSampler. Applied inside every CV fold through an `imblearn.Pipeline`. Off by default; researcher toggles through the menu accordion.

**Edge-deployment constraint.** Every best-per-family model is exported to ONNX, numerical-equivalence-checked against the native sklearn output (< 1e-4 abs diff on 100 val rows), and benchmarked for CPU latency + file size. Sub-50 MB / sub-100 ms targets are flagged in the report.

**Troubleshooting.** See [`ERROR_LOG.md`](ERROR_LOG.md)."""


# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import json
import os
import shutil
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Any

import numpy as np
import pandas as pd

RUNS_ROOT = Path("data/runs")

# Canonical 13 target states (duplicated from M7 - TODO lift to backend/core).
EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                  "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]

EMOTION_COLORS: dict[str, str] = {
    "Happy":    "#FFD23F", "Anger":    "#E63946", "Fear":     "#8338EC",
    "Sad":      "#457B9D", "Disgust":  "#6A994E", "Surprise": "#F4A261",
    "Hunger":   "#B5651D", "Thirst":   "#48CAE4", "Toilet":   "#A98467",
    "Tired":    "#9D8189", "SIB":      "#9D0208", "ATO":      "#D00000",
    "GAB":      "#F48C06",
}

SIGNAL_TO_MODALITY = {
    "EDA": "EDA", "BVP": "BVP_IBI", "IBI": "BVP_IBI",
    "ST":  "ST",  "ACC": "ACC",     "RR":  "RR",
}

M8A_SOURCE_TAG = "m8a_v1"

# Default hyperparameters / toggles.
WINDOW_CHOICES = [15, 30]
DEFAULT_SEED = 42
DEFAULT_N_ITER_HPO = 20
DEFAULT_CV_FOLDS = 5
DEFAULT_CORR_TOL = 1e-4                     # ONNX equivalence tolerance
DEFAULT_LATENCY_BENCH_N = 200               # how many inference runs for bench
DEFAULT_TOP_FAMILIES = ["DecisionTree", "RandomForest", "SVM", "LogReg",
                        "XGBoost", "KMeans", "GMM", "IsolationForest"]
DEFAULT_STRATEGIES = ["feature_level", "decision_level", "per_modality"]
DEFAULT_DLF_COMBINER = "soft_vote"          # or "stacking_lr"
MIN_USERS_FOR_M8A = 1

# SMOTE defaults.
DEFAULT_SMOTE_STRATEGY = "none"             # "none" | "smote" | "borderline" | "adasyn" | "random_over"
DEFAULT_SMOTE_SAMPLING = "not majority"     # imblearn sampling_strategy string
DEFAULT_SMOTE_K = 5
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## Design

### Model menu

| Family              | Estimator                        | HPO grid                                                                                                 |
|---------------------|----------------------------------|---------------------------------------------------------------------------------------------------------|
| DecisionTree        | `DecisionTreeClassifier`         | `max_depth ∈ {None, 5, 10, 20}`, `min_samples_split ∈ {2, 5, 10}`, `class_weight="balanced"`             |
| RandomForest        | `RandomForestClassifier`         | `n_estimators ∈ {100, 200, 500}`, `max_depth ∈ {None, 10, 20}`, `min_samples_leaf ∈ {1, 2, 5}`           |
| SVM                 | `SVC(probability=True)`          | `kernel ∈ {rbf, linear}`, `C ∈ logspace(-2, 2, 5)`, `gamma ∈ {scale, auto}`                              |
| LogReg              | `LogisticRegression` (multinom.) | `C ∈ logspace(-2, 2, 5)`, `penalty ∈ {l2}` (plus `l1`/saga), `class_weight="balanced"`                   |
| XGBoost             | `XGBClassifier`                  | `n_estimators ∈ {100, 300, 500}`, `max_depth ∈ {3, 6, 10}`, `learning_rate ∈ {0.01, 0.05, 0.1}`          |
| KMeans              | `KMeans` + `ClusterThenLabel`    | `n_clusters ∈ {13, 26, 39}`                                                                              |
| GMM                 | `GaussianMixture` + `ClusterThenLabel` | `n_components ∈ {13, 26}`, `covariance_type ∈ {full, diag}`                                         |
| IsolationForest     | `OneVsRestIsolationForest`       | `n_estimators ∈ {100, 200}`                                                                              |

### Strategies

- **Feature-level fusion (FLF)** — one model per family on `fusion/feature_level_<W>s.parquet`.
- **Decision-level fusion (DLF)** — one per-modality model per family, combined via `soft_vote` (mean of per-class probabilities) or `stacking_lr` (LogisticRegression meta-learner on stacked probas).
- **Per-modality baselines** — per-modality models reported standalone so each signal's unimodal ceiling is visible in the report.

### Leakage safety

Standardisation happens inside `sklearn.pipeline.Pipeline([StandardScaler(), estimator])`. SMOTE resamplers sit in `imblearn.pipeline.Pipeline` so they only touch the training fold — the val/test folds never see synthetic samples. Test rows are held out from HPO entirely; HPO's CV runs on train only.

### Class-imbalance — `code-helpers-smote` module

`SmoteConfig(strategy, sampling_strategy, k_neighbors, seed)` plus `resample_training_set(X_train, y_train, cfg)` returning `(X_resampled, y_resampled, stats)`. Per-strategy variants from imbalanced-learn: `SMOTE`, `BorderlineSMOTE`, `ADASYN`, `RandomOverSampler`. Before/after class counts are logged; a `LeakageError` is raised if a caller accidentally passes val/test indices. Synthetic-sample count is UserWarning-emitted at every non-trivial resample.

### Edge deployment

Every best-per-family estimator is converted via `skl2onnx.convert_sklearn(...)` (XGBoost uses `onnxmltools`), then run through `onnxruntime.InferenceSession` against a 100-row val sample for numerical equivalence (< 1e-4 abs diff). File size and CPU latency (mean + p95 over 200 inference calls) are recorded in `edge_exports/size_latency.csv`. Optional INT8 dynamic-quantization shrinks the artefact further when the researcher toggles it on.

### Output layout

```text
data/runs/<run_id>/models/M8A-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                 # source_tag="m8a_v1", source_run, source_fe_ids,
                                #   families, strategies, windows, seed, packages,
                                #   smote, n_train/val/test, elapsed_s
  classifiers/
    feature_level/<family>/<W>s/{model.joblib, metrics.json, hpo_results.csv}
    decision_level/<family>/<W>s/{per_modality/<mod>.joblib, combiner.joblib, metrics.json, hpo_results.csv}
    per_modality_baseline/<family>/<W>s/<mod>/{model.joblib, metrics.json}
  edge_exports/
    <family>_<strategy>_<W>s.onnx
    size_latency.csv
    equivalence.json
  qc.json                       # per-fold smote stats, per-family convergence flags
  comparison_report.html        # primary deliverable
  figures/*.html                # dashboards, confusion matrices, per-class F1, hpo scatter, size/latency
```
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
            warnings.warn(f"parquet write failed ({ex!r}); falling back to CSV at {path}",
                          UserWarning)
            df.to_csv(tmp, index=False)
    else:
        df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _auto_m8a_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"M8A-{stamp}-*")] if base.exists() else []
    return f"M8A-{stamp}-{len(existing) + 1:04d}"


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "imblearn",
                 "onnx", "onnxruntime", "skl2onnx", "onnxmltools",
                 "plotly", "jinja2", "joblib"):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs


def _dual(machine: Any, display: str) -> dict:
    """Dual-key {machine, display} value used throughout metrics JSON."""
    return {"machine": machine, "display": display}
'''


# ────────────────────────── 5. code-helpers-data ───────────────────────
CODE_HELPERS_DATA = '''AUX_COLS = ("uid", "t_start", "t_end", "target_label",
            "event_id", "category", "partition")


def _latest_fe_id(user_dir: Path) -> str | None:
    fe_root = user_dir / "features"
    if not fe_root.exists():
        return None
    cands = sorted(fe_root.glob("FE-*"))
    return cands[-1].name if cands else None


def _collect_feature_parquets(run_folder: Path, window_s: int, layer: str,
                              modality: str | None = None) -> list[tuple[str, Path]]:
    """Return [(user_id, parquet_path), ...] for every user with an FE-*/fusion/... file.

    layer ∈ {"feature_level", "decision_level"}.
    """
    out: list[tuple[str, Path]] = []
    for ud in sorted(run_folder.iterdir()):
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        fe = _latest_fe_id(ud)
        if fe is None:
            continue
        fusion_dir = ud / "features" / fe / "fusion"
        if layer == "feature_level":
            p = fusion_dir / f"feature_level_{window_s}s.parquet"
        else:
            if modality is None:
                raise ValueError("decision_level layer requires a modality")
            p = fusion_dir / f"decision_level_inputs_{window_s}s" / f"{modality}.parquet"
        if p.exists() and p.stat().st_size > 0:
            out.append((ud.name, p))
    return out


def load_feature_level(run_folder: Path, window_s: int) -> pd.DataFrame:
    """Concatenate every user's feature_level_<W>s parquet into one DataFrame.

    Filters to labelled rows (target_label not None/NaN) so downstream
    supervised training sees usable targets. Unsupervised families are
    trained on the same filtered set for apples-to-apples comparison.
    """
    parts = _collect_feature_parquets(run_folder, window_s, "feature_level")
    if not parts:
        return pd.DataFrame()
    frames = [pd.read_parquet(p) for _, p in parts]
    df = pd.concat(frames, ignore_index=True)
    # Drop rows with no label - cannot train a classifier on None.
    if "target_label" in df.columns:
        df = df[df["target_label"].notna() & (df["target_label"].astype(str) != "None")]
    df = df.reset_index(drop=True)
    return df


def load_decision_level(run_folder: Path, window_s: int) -> dict[str, pd.DataFrame]:
    """Return {modality: concatenated DataFrame}.

    Modalities discovered from the first user with that window's folder.
    Only labelled rows are retained (see load_feature_level).
    """
    modalities: set[str] = set()
    for ud in sorted(run_folder.iterdir()):
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        fe = _latest_fe_id(ud)
        if fe is None:
            continue
        dl_dir = ud / "features" / fe / "fusion" / f"decision_level_inputs_{window_s}s"
        if dl_dir.exists():
            for f in dl_dir.glob("*.parquet"):
                modalities.add(f.stem)
    out: dict[str, pd.DataFrame] = {}
    for mod in sorted(modalities):
        parts = _collect_feature_parquets(run_folder, window_s, "decision_level",
                                          modality=mod)
        if not parts:
            continue
        frames = [pd.read_parquet(p) for _, p in parts]
        df = pd.concat(frames, ignore_index=True)
        if "target_label" in df.columns:
            df = df[df["target_label"].notna() & (df["target_label"].astype(str) != "None")]
        out[mod] = df.reset_index(drop=True)
    return out


def partition_mask(df: pd.DataFrame, phase: str) -> np.ndarray:
    if "partition" not in df.columns or df.empty:
        return np.zeros(len(df), dtype=bool)
    return (df["partition"].astype(str) == phase).to_numpy()


def xy_split(df: pd.DataFrame, label_col: str = "target_label",
             aux_cols: tuple = AUX_COLS
             ) -> tuple[pd.DataFrame, pd.Series]:
    feat_cols = [c for c in df.columns if c not in aux_cols]
    X = df[feat_cols].copy()
    # Coerce to float, fill NaN (M7 PSD rows are NaN for short windows).
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.fillna(0.0)
    y = df[label_col].astype(str) if label_col in df.columns else pd.Series([], dtype=str)
    return X, y


# Inline self-test.
def _run_inline_data_tests() -> None:
    dummy = pd.DataFrame({
        "uid":          ["user_001"] * 6,
        "t_start":      np.arange(6, dtype=float),
        "t_end":        np.arange(6, dtype=float) + 15.0,
        "target_label": ["Happy", "Anger", "Happy", "Sad", "Anger", "Happy"],
        "event_id":     [None] * 6,
        "category":     ["affective"] * 6,
        "partition":    ["train", "train", "val", "train", "val", "test"],
        "f1":           [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "f2":           [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })
    X, y = xy_split(dummy)
    assert X.shape == (6, 2), X.shape
    assert set(y) == {"Happy", "Anger", "Sad"}, set(y)
    tm = partition_mask(dummy, "train")
    assert tm.sum() == 3, tm.sum()
    assert X.dtypes.apply(lambda d: np.issubdtype(d, np.floating)).all()


try:
    _run_inline_data_tests()
    print("code-helpers-data self-tests OK")
except AssertionError as e:
    print(f"code-helpers-data self-tests FAILED: {e}")
    raise
'''


# ────────────────────────── 6. code-helpers-smote ──────────────────────
CODE_HELPERS_SMOTE = '''class LeakageError(RuntimeError):
    """Raised when resample_training_set is called with val/test indices."""


@dataclass
class SmoteConfig:
    strategy: str = "none"                                        # none | smote | borderline | adasyn | random_over
    sampling_strategy: Any = "not majority"                        # imblearn sampling_strategy
    k_neighbors: int = 5
    seed: int = DEFAULT_SEED


# Module-level tracker used by the leakage guard. The caller sets it to the
# index-sets of val/test BEFORE any CV loop; the resampler asserts that the
# incoming X_train index doesn't intersect those sets.
_LEAKAGE_INDICES: dict[str, set] = {"val": set(), "test": set()}


def _build_resampler(cfg: SmoteConfig):
    """Return an imblearn resampler or None for strategy='none'."""
    if cfg.strategy == "none":
        return None
    from imblearn.over_sampling import (
        SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler,
    )
    kw: dict = {"random_state": int(cfg.seed)}
    if cfg.sampling_strategy is not None:
        kw["sampling_strategy"] = cfg.sampling_strategy
    if cfg.strategy == "smote":
        return SMOTE(k_neighbors=int(cfg.k_neighbors), **kw)
    if cfg.strategy == "borderline":
        return BorderlineSMOTE(k_neighbors=int(cfg.k_neighbors), **kw)
    if cfg.strategy == "adasyn":
        return ADASYN(n_neighbors=int(cfg.k_neighbors), **kw)
    if cfg.strategy == "random_over":
        return RandomOverSampler(**kw)
    raise ValueError(f"unknown SMOTE strategy {cfg.strategy!r}")


def _safe_k_neighbors(y: np.ndarray, requested: int) -> int:
    """Clamp k_neighbors to min_class_count - 1 to avoid sklearn ValueError."""
    counts = pd.Series(y).value_counts().values
    min_cnt = int(counts.min()) if len(counts) else 0
    safe = max(1, min(int(requested), min_cnt - 1))
    return safe


def resample_training_set(X_train: pd.DataFrame, y_train: np.ndarray,
                          cfg: SmoteConfig) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Apply the SMOTE variant described by cfg to the TRAIN fold only.

    Returns the resampled (X, y) plus a stats dict for logging. Raises
    LeakageError if any row of X_train also appears in the val/test
    leakage registry.
    """
    # Leakage guard.
    idx_set = set(X_train.index.tolist())
    for phase in ("val", "test"):
        overlap = idx_set & _LEAKAGE_INDICES.get(phase, set())
        if overlap:
            raise LeakageError(
                f"resample_training_set saw {len(overlap)} rows that also "
                f"appear in the '{phase}' partition; aborting."
            )

    y_arr = np.asarray(y_train)
    before = pd.Series(y_arr).value_counts().to_dict()
    stats: dict = {
        "strategy": cfg.strategy,
        "sampling_strategy": cfg.sampling_strategy,
        "k_neighbors": int(cfg.k_neighbors),
        "n_before": int(len(y_arr)),
        "per_class_before": {str(k): int(v) for k, v in before.items()},
    }
    if cfg.strategy == "none" or len(y_arr) == 0:
        stats.update({"n_after": int(len(y_arr)),
                      "per_class_after": stats["per_class_before"],
                      "synthetic_count": 0, "real_count": int(len(y_arr)),
                      "neighbors_adjusted": False})
        return X_train.copy(), y_arr.copy(), stats

    safe_k = _safe_k_neighbors(y_arr, cfg.k_neighbors)
    adjusted = safe_k != int(cfg.k_neighbors)
    if adjusted:
        warnings.warn(
            f"SMOTE k_neighbors={cfg.k_neighbors} > min_class_count - 1; "
            f"clamped to {safe_k}.", UserWarning,
        )
    use_cfg = SmoteConfig(strategy=cfg.strategy,
                          sampling_strategy=cfg.sampling_strategy,
                          k_neighbors=safe_k, seed=cfg.seed)
    resampler = _build_resampler(use_cfg)
    try:
        X_rs, y_rs = resampler.fit_resample(X_train, y_arr)
    except Exception as ex:
        warnings.warn(
            f"SMOTE/{cfg.strategy} failed ({ex!r}); returning unresampled "
            "train fold.", UserWarning,
        )
        stats.update({"n_after": int(len(y_arr)),
                      "per_class_after": stats["per_class_before"],
                      "synthetic_count": 0, "real_count": int(len(y_arr)),
                      "neighbors_adjusted": adjusted, "failed": str(ex)})
        return X_train.copy(), y_arr.copy(), stats

    X_out = pd.DataFrame(X_rs, columns=X_train.columns)
    y_out = np.asarray(y_rs)
    after = pd.Series(y_out).value_counts().to_dict()
    synthetic = max(0, int(len(y_out) - len(y_arr)))
    stats.update({
        "n_after": int(len(y_out)),
        "per_class_after": {str(k): int(v) for k, v in after.items()},
        "synthetic_count": synthetic,
        "real_count": int(len(y_arr)),
        "neighbors_adjusted": adjusted,
    })
    if synthetic > 0:
        warnings.warn(
            f"SMOTE/{cfg.strategy}: generated {synthetic} synthetic sample(s); "
            f"train size {stats['n_before']} -> {stats['n_after']}.",
            UserWarning,
        )
    return X_out, y_out, stats


# Inline self-tests.
def _run_inline_smote_tests() -> None:
    # (a) Balanced fixture -- unchanged by SMOTE.
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = np.array(["A"] * 30 + ["B"] * 30)
    X_rs, y_rs, st = resample_training_set(X, y, SmoteConfig(strategy="smote", k_neighbors=3))
    assert len(X_rs) == len(y_rs), (len(X_rs), len(y_rs))
    assert st["n_after"] >= st["n_before"], st
    # (b) Imbalanced -- rebalances.
    X2 = pd.DataFrame(rng.normal(size=(40, 3)), columns=list("xyz"))
    y2 = np.array(["A"] * 30 + ["B"] * 7 + ["C"] * 3)
    X2_rs, y2_rs, st2 = resample_training_set(
        X2, y2, SmoteConfig(strategy="smote", sampling_strategy="not majority",
                            k_neighbors=2))
    assert st2["n_after"] >= st2["n_before"], st2
    # (c) Small minority < k_neighbors -- warning emitted, clamped.
    X3 = pd.DataFrame(rng.normal(size=(12, 2)), columns=["u", "v"])
    y3 = np.array(["A"] * 10 + ["B"] * 2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, _, st3 = resample_training_set(
            X3, y3, SmoteConfig(strategy="smote", k_neighbors=5))
        assert st3.get("neighbors_adjusted") is True, st3
    # (d) Leakage guard.
    global _LEAKAGE_INDICES
    _LEAKAGE_INDICES["val"] = {0, 1, 2}
    X4 = pd.DataFrame(rng.normal(size=(6, 2)), columns=["u", "v"], index=[0, 1, 2, 3, 4, 5])
    y4 = np.array(["A"] * 4 + ["B"] * 2)
    try:
        resample_training_set(X4, y4, SmoteConfig(strategy="smote", k_neighbors=1))
    except LeakageError:
        pass
    else:
        raise AssertionError("expected LeakageError when indices overlap val set")
    _LEAKAGE_INDICES["val"] = set()
    # (e) Strategy='none' is a no-op.
    X_out, y_out, st5 = resample_training_set(X, y, SmoteConfig(strategy="none"))
    assert st5["synthetic_count"] == 0, st5
    assert len(X_out) == len(X) and len(y_out) == len(y)


try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _run_inline_smote_tests()
    print("code-helpers-smote self-tests OK")
except AssertionError as e:
    print(f"code-helpers-smote self-tests FAILED: {e}")
    raise
'''


# ─────────────────────── 7. code-helpers-pipeline ──────────────────────
# ───────────────────── 6a. code-helpers-device ────────────────────────
# Portable device / ONNX-EP detection. CUDA > DirectML > CPU.
# Defined BEFORE the pipeline cell so sklearn-intelex's patch installs
# before any sklearn estimator class is instantiated downstream.
CODE_HELPERS_DEVICE = '''# === device / EP detection (portable across CUDA, DirectML, CPU) ===

def _pick_ort_providers() -> list[str]:
    """Return ordered ONNX Runtime providers list. CUDA > DML > CPU.

    Set ORT_EP_OVERRIDE=cpu to force CPU (debugging / numerics check).
    """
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


def _xgb_kwargs_for_device() -> dict:
    """XGBoost device kwargs. Auto-picks CUDA when torch.cuda is available."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"tree_method": "hist", "device": "cuda"}
    except Exception:
        pass
    return {"tree_method": "hist", "device": "cpu"}


def _maybe_patch_sklearn_intel() -> bool:
    """Apply Intel oneAPI sklearn fast paths when available (Intel CPU / iGPU).

    No-op on non-Intel hardware. Set SKLEARN_INTELEX=0 to disable.
    """
    if os.environ.get("SKLEARN_INTELEX", "1") == "0":
        return False
    try:
        from sklearnex import patch_sklearn
        patch_sklearn()
        print("M8a: sklearn-intelex patch applied (Intel oneAPI fast paths)")
        return True
    except ImportError:
        return False


_SKLEARN_INTELEX_ACTIVE = _maybe_patch_sklearn_intel()
print(f"M8a: ORT providers preferred order = {_pick_ort_providers()}")
print(f"M8a: XGBoost device kwargs        = {_xgb_kwargs_for_device()}")
'''


# ───────────────────── 7. code-helpers-pipeline ────────────────────────
CODE_HELPERS_PIPELINE = '''from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.base import BaseEstimator, ClassifierMixin

try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except Exception:
    ImbPipeline = None
    HAS_IMBLEARN = False

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    XGBClassifier = None
    HAS_XGB = False


SUPERVISED_FAMILIES = {"DecisionTree", "RandomForest", "SVM", "LogReg", "XGBoost"}
UNSUPERVISED_FAMILIES = {"KMeans", "GMM", "IsolationForest"}


def default_estimator(family: str, seed: int = DEFAULT_SEED):
    """Instantiate the default estimator for a family (used when HPO skipped)."""
    if family == "DecisionTree":
        return DecisionTreeClassifier(random_state=seed, class_weight="balanced")
    if family == "RandomForest":
        return RandomForestClassifier(n_estimators=100, random_state=seed,
                                       class_weight="balanced", n_jobs=1)
    if family == "SVM":
        return SVC(probability=True, random_state=seed, class_weight="balanced")
    if family == "LogReg":
        return LogisticRegression(max_iter=2000, random_state=seed,
                                   class_weight="balanced", n_jobs=1)
    if family == "XGBoost":
        if not HAS_XGB:
            raise RuntimeError("xgboost not installed")
        return XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=seed, n_jobs=1,
            use_label_encoder=False, eval_metric="mlogloss",
            verbosity=0,
            **_xgb_kwargs_for_device(),
        )
    if family == "KMeans":
        return _cluster_then_label_from("KMeans", 13, seed)
    if family == "GMM":
        return _cluster_then_label_from("GMM", 13, seed)
    if family == "IsolationForest":
        return OneVsRestIsolationForest(n_estimators=100, random_state=seed)
    raise ValueError(f"unknown family {family!r}")


def _hpo_grid(family: str) -> dict:
    """Small, fast HPO grid for RandomizedSearchCV. Smaller than the plan's
    published grid because the 2-user fixture + headless-check budget force
    short runs; production researchers can override via menu advanced."""
    if family == "DecisionTree":
        return {
            "est__max_depth":         [None, 5, 10, 20],
            "est__min_samples_split": [2, 5, 10],
        }
    if family == "RandomForest":
        return {
            "est__n_estimators":      [100, 200, 500],
            "est__max_depth":         [None, 10, 20],
            "est__min_samples_leaf":  [1, 2, 5],
        }
    if family == "SVM":
        return {
            "est__kernel": ["rbf", "linear"],
            "est__C":      [0.1, 1.0, 10.0],
            "est__gamma":  ["scale", "auto"],
        }
    if family == "LogReg":
        return {
            "est__C":       [0.1, 1.0, 10.0],
            "est__penalty": ["l2"],
        }
    if family == "XGBoost":
        return {
            "est__n_estimators":   [100, 300, 500],
            "est__max_depth":      [3, 6, 10],
            "est__learning_rate":  [0.01, 0.05, 0.1],
        }
    if family == "KMeans":
        return {"est__n_clusters": [13, 26]}
    if family == "GMM":
        return {"est__n_components": [13, 26],
                "est__covariance_type": ["full", "diag"]}
    if family == "IsolationForest":
        return {"est__n_estimators": [100, 200]}
    return {}


def build_pipeline(family: str, smote_cfg: "SmoteConfig" | None = None,
                   seed: int = DEFAULT_SEED):
    """Return sklearn/imblearn pipeline: StandardScaler -> [Resampler] -> estimator.

    Supervised families wrap an optional SMOTE resampler inside imblearn.Pipeline;
    unsupervised families skip SMOTE (documented in the plan)."""
    est = default_estimator(family, seed=seed)
    steps = [("scaler", StandardScaler())]
    use_smote = (smote_cfg is not None and smote_cfg.strategy != "none"
                 and family in SUPERVISED_FAMILIES and HAS_IMBLEARN)
    if use_smote:
        from imblearn.over_sampling import (
            SMOTE, BorderlineSMOTE, ADASYN, RandomOverSampler,
        )
        if smote_cfg.strategy == "smote":
            resampler = SMOTE(random_state=smote_cfg.seed,
                              k_neighbors=smote_cfg.k_neighbors,
                              sampling_strategy=smote_cfg.sampling_strategy)
        elif smote_cfg.strategy == "borderline":
            resampler = BorderlineSMOTE(random_state=smote_cfg.seed,
                                        k_neighbors=smote_cfg.k_neighbors,
                                        sampling_strategy=smote_cfg.sampling_strategy)
        elif smote_cfg.strategy == "adasyn":
            resampler = ADASYN(random_state=smote_cfg.seed,
                               n_neighbors=smote_cfg.k_neighbors,
                               sampling_strategy=smote_cfg.sampling_strategy)
        elif smote_cfg.strategy == "random_over":
            resampler = RandomOverSampler(random_state=smote_cfg.seed,
                                          sampling_strategy=smote_cfg.sampling_strategy)
        else:
            resampler = None
        if resampler is not None:
            steps.append(("smote", resampler))
    steps.append(("est", est))
    if use_smote:
        return ImbPipeline(steps)
    return Pipeline([(k, v) for k, v in steps if k != "smote"])
'''


# ─────────────────── 7b. code-helpers-unsupervised ─────────────────────
CODE_HELPERS_UNSUPERVISED = '''class ClusterThenLabel(BaseEstimator, ClassifierMixin):
    """Wrap a clusterer (KMeans / GMM) so it exposes .predict / .predict_proba.

    Fit: cluster the train X, then for each cluster record the majority label
    of its training members. Predict: cluster the new X, map cluster ->
    majority label. Predict_proba (KMeans): one-hot by cluster, then matmul
    by the cluster-to-label probability matrix. Predict_proba (GMM): uses
    soft responsibilities directly.
    """

    def __init__(self, backend: str = "KMeans", n_clusters: int = 13,
                 n_components: int | None = None, covariance_type: str = "full",
                 random_state: int = DEFAULT_SEED, n_init: int = 10):
        self.backend = backend
        self.n_clusters = n_clusters
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.n_init = n_init

    def _build(self):
        if self.backend == "KMeans":
            k = int(self.n_clusters)
            return KMeans(n_clusters=k, random_state=self.random_state,
                          n_init=self.n_init)
        if self.backend == "GMM":
            k = int(self.n_components or self.n_clusters)
            return GaussianMixture(n_components=k, random_state=self.random_state,
                                   covariance_type=self.covariance_type)
        raise ValueError(f"unknown backend {self.backend!r}")

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array(sorted(np.unique(y)))
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        self._model = self._build()
        if self.backend == "GMM":
            self._model.fit(X)
            clusters = self._model.predict(X)
            n_k = int(self._model.n_components)
        else:
            clusters = self._model.fit_predict(X)
            n_k = int(self._model.n_clusters)
        # Build cluster -> label probability matrix.
        mat = np.zeros((n_k, len(self.classes_)), dtype=float)
        for c, lab in zip(clusters, y):
            mat[c, class_to_idx[lab]] += 1.0
        row_sums = mat.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        self._cluster_label_probs = mat / row_sums
        # For empty clusters, fall back to global class prior.
        global_prior = np.bincount(
            [class_to_idx[l] for l in y], minlength=len(self.classes_)
        ).astype(float)
        if global_prior.sum() > 0:
            global_prior = global_prior / global_prior.sum()
        else:
            global_prior = np.full(len(self.classes_), 1.0 / len(self.classes_))
        empty = mat.sum(axis=1) == 0
        if empty.any():
            self._cluster_label_probs[empty] = global_prior
        return self

    def predict_proba(self, X):
        if self.backend == "GMM":
            soft = self._model.predict_proba(X)                   # (n, n_k)
            return soft @ self._cluster_label_probs
        clusters = self._model.predict(X)
        oh = np.zeros((len(X), self._cluster_label_probs.shape[0]), dtype=float)
        oh[np.arange(len(X)), clusters] = 1.0
        return oh @ self._cluster_label_probs

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def _cluster_then_label_from(backend: str, n_clusters: int, seed: int):
    if backend == "KMeans":
        return ClusterThenLabel(backend="KMeans", n_clusters=n_clusters,
                                random_state=seed)
    if backend == "GMM":
        return ClusterThenLabel(backend="GMM", n_components=n_clusters,
                                covariance_type="full", random_state=seed)
    raise ValueError(backend)


class OneVsRestIsolationForest(BaseEstimator, ClassifierMixin):
    """Fit one IsolationForest per class on that class's train rows only.

    At inference, compute each model's decision_function and map the
    resulting score vector through a softmax to produce pseudo-probabilities.
    argmax over classes picks the predicted label.
    """

    def __init__(self, n_estimators: int = 100, contamination: str = "auto",
                 max_samples: Any = "auto", random_state: int = DEFAULT_SEED):
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array(sorted(np.unique(y)))
        self._models: dict = {}
        for cls in self.classes_:
            mask = (y == cls)
            n_cls = int(mask.sum())
            if n_cls < 2:
                self._models[cls] = None
                continue
            mdl = IsolationForest(
                n_estimators=int(self.n_estimators),
                contamination=self.contamination,
                max_samples=self.max_samples,
                random_state=self.random_state,
            )
            try:
                mdl.fit(np.asarray(X)[mask])
                self._models[cls] = mdl
            except Exception:
                self._models[cls] = None
        # Class prior for classes that couldn't train.
        prior = np.bincount(
            [list(self.classes_).index(c) for c in y], minlength=len(self.classes_)
        ).astype(float)
        prior = prior / max(1.0, prior.sum())
        self._prior = prior
        return self

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X)
        out = np.zeros((len(X), len(self.classes_)), dtype=float)
        for i, cls in enumerate(self.classes_):
            mdl = self._models.get(cls)
            if mdl is None:
                out[:, i] = self._prior[i]
            else:
                try:
                    out[:, i] = mdl.decision_function(X)
                except Exception:
                    out[:, i] = self._prior[i]
        return out

    def predict_proba(self, X):
        scores = self.decision_function(X)
        # Softmax over classes.
        z = scores - scores.max(axis=1, keepdims=True)
        ez = np.exp(z)
        return ez / np.clip(ez.sum(axis=1, keepdims=True), 1e-12, None)

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def _run_inline_unsup_tests() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, size=(30, 3)),
                   rng.normal(4, 1, size=(30, 3)),
                   rng.normal(-4, 1, size=(30, 3))])
    y = np.array(["A"] * 30 + ["B"] * 30 + ["C"] * 30)
    for backend in ("KMeans", "GMM"):
        m = ClusterThenLabel(backend=backend, n_clusters=3, random_state=0,
                             n_components=3 if backend == "GMM" else None)
        m.fit(X, y)
        pp = m.predict_proba(X)
        assert pp.shape == (90, 3), pp.shape
        assert np.allclose(pp.sum(axis=1), 1.0, atol=1e-6), pp.sum(axis=1)
        pred = m.predict(X)
        assert pred.shape == (90,), pred.shape
    m_if = OneVsRestIsolationForest(n_estimators=20, random_state=0)
    m_if.fit(X, y)
    pp = m_if.predict_proba(X)
    assert pp.shape == (90, 3), pp.shape
    assert np.allclose(pp.sum(axis=1), 1.0, atol=1e-6), pp.sum(axis=1)


try:
    _run_inline_unsup_tests()
    print("code-helpers-unsupervised self-tests OK")
except AssertionError as e:
    print(f"code-helpers-unsupervised self-tests FAILED: {e}")
    raise
'''


# ─────────────────────── 8. code-helpers-hpo ───────────────────────────
CODE_HELPERS_HPO = '''from sklearn.model_selection import (
    RandomizedSearchCV, StratifiedKFold, KFold,
)


def _feasible_cv(y: np.ndarray, cv_folds: int) -> int:
    """Clamp cv_folds so every class has >= fold-many members (required by
    StratifiedKFold). Returns 0 if even 2 folds is infeasible."""
    counts = pd.Series(y).value_counts().values
    min_cnt = int(counts.min()) if len(counts) else 0
    if min_cnt < 2:
        return 0
    return min(int(cv_folds), int(min_cnt))


def tune(family: str, X_tr: pd.DataFrame, y_tr: np.ndarray,
         smote_cfg: "SmoteConfig" | None = None,
         n_iter: int = DEFAULT_N_ITER_HPO, cv_folds: int = DEFAULT_CV_FOLDS,
         seed: int = DEFAULT_SEED) -> tuple[Any, pd.DataFrame, dict]:
    """Return (best_est, cv_results_df, info).

    Skips HPO gracefully when the fixture is too thin (no feasible CV or no
    HPO grid). Emits a recorded reason in `info["hpo_skipped"]` so the
    notebook can still finish headlessly on the 2-user fixture."""
    info: dict = {"family": family, "n_iter": int(n_iter),
                  "cv_folds_requested": int(cv_folds)}
    pipe = build_pipeline(family, smote_cfg=smote_cfg, seed=seed)
    grid = _hpo_grid(family)
    cv = _feasible_cv(y_tr, cv_folds)
    if cv < 2 or not grid or len(y_tr) < 4:
        # Fallback: fit with defaults, no HPO.
        pipe.fit(X_tr, y_tr)
        info.update({"hpo_skipped": True,
                     "reason": "insufficient_samples_or_no_grid",
                     "cv_folds_used": 0, "n_iter_used": 0})
        return pipe, pd.DataFrame(), info

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search = RandomizedSearchCV(
            pipe, grid, n_iter=int(n_iter), cv=StratifiedKFold(n_splits=cv, shuffle=True,
                                                                random_state=seed),
            scoring="f1_macro", random_state=seed, refit=True, n_jobs=1,
            error_score=np.nan,
        )
        try:
            search.fit(X_tr, y_tr)
        except Exception as ex:
            pipe.fit(X_tr, y_tr)
            info.update({"hpo_skipped": True, "reason": f"hpo_failed: {ex!r}",
                         "cv_folds_used": int(cv), "n_iter_used": int(n_iter)})
            return pipe, pd.DataFrame(), info

    cv_df = pd.DataFrame(search.cv_results_)
    info.update({"hpo_skipped": False,
                 "best_score": float(search.best_score_),
                 "best_params": {k: str(v) for k, v in search.best_params_.items()},
                 "cv_folds_used": int(cv), "n_iter_used": int(n_iter)})
    return search.best_estimator_, cv_df, info


def _run_inline_hpo_tests() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = np.array(["A"] * 30 + ["B"] * 30)
    best, cv_df, info = tune("DecisionTree", X, y, n_iter=2, cv_folds=2, seed=0)
    assert hasattr(best, "predict"), "best is not a fitted estimator"
    if info.get("hpo_skipped") is False:
        assert len(cv_df) >= 1, cv_df
    # Insufficient samples -> skipped.
    X_small = pd.DataFrame(rng.normal(size=(3, 2)), columns=["a", "b"])
    y_small = np.array(["A", "A", "B"])
    _, _, info2 = tune("DecisionTree", X_small, y_small, n_iter=2, cv_folds=5, seed=0)
    assert info2["hpo_skipped"] is True, info2


try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _run_inline_hpo_tests()
    print("code-helpers-hpo self-tests OK")
except AssertionError as e:
    print(f"code-helpers-hpo self-tests FAILED: {e}")
    raise
'''


# ─────────────────────── 9. code-helpers-fusion ────────────────────────
CODE_HELPERS_FUSION = '''from sklearn.linear_model import LogisticRegression as _LR


class SoftVoteCombiner:
    """Average per-class probabilities across per-modality classifiers.

    Args:
        per_modality_models: {modality: fitted_estimator}
        classes_: ordered label axis (from one reference estimator).
        weights: optional per-modality weights (e.g. val macro-F1). Normalised
                 to sum to 1.0 across modalities. None -> equal weights.
    """

    def __init__(self, classes_: np.ndarray, weights: dict[str, float] | None = None):
        self.classes_ = np.asarray(classes_)
        self.weights = weights or {}

    def _align(self, est, X_mod: pd.DataFrame) -> np.ndarray:
        proba = est.predict_proba(X_mod)
        est_classes = list(getattr(est, "classes_", self.classes_))
        aligned = np.zeros((len(X_mod), len(self.classes_)), dtype=float)
        for i, cls in enumerate(self.classes_):
            if cls in est_classes:
                j = est_classes.index(cls)
                aligned[:, i] = proba[:, j]
        return aligned

    def predict_proba(self, per_mod_X: dict[str, pd.DataFrame],
                      per_mod_est: dict[str, Any]) -> np.ndarray:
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

    def predict(self, per_mod_X, per_mod_est) -> np.ndarray:
        pr = self.predict_proba(per_mod_X, per_mod_est)
        return self.classes_[np.argmax(pr, axis=1)] if len(pr) else np.array([], dtype=object)


class StackingLRCombiner:
    """Meta-learner: LogisticRegression trained on stacked per-modality probas."""

    def __init__(self, classes_: np.ndarray, seed: int = DEFAULT_SEED):
        self.classes_ = np.asarray(classes_)
        self.seed = seed
        self._lr = _LR(max_iter=2000, random_state=seed, class_weight="balanced")

    def _stack(self, per_mod_X, per_mod_est) -> np.ndarray:
        parts = []
        for m, est in per_mod_est.items():
            X_m = per_mod_X.get(m)
            if X_m is None or X_m.empty:
                continue
            p = est.predict_proba(X_m)
            # Align columns to self.classes_.
            est_classes = list(getattr(est, "classes_", self.classes_))
            aligned = np.zeros((len(X_m), len(self.classes_)), dtype=float)
            for i, cls in enumerate(self.classes_):
                if cls in est_classes:
                    j = est_classes.index(cls)
                    aligned[:, i] = p[:, j]
            parts.append(aligned)
        return np.hstack(parts) if parts else np.zeros((0, 0))

    def fit(self, per_mod_X: dict, per_mod_est: dict, y: np.ndarray):
        stacked = self._stack(per_mod_X, per_mod_est)
        if stacked.shape[0] == 0 or len(set(y)) < 2:
            self._lr = None
            return self
        self._lr.fit(stacked, y)
        return self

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


def train_decision_fusion(per_mod_est: dict[str, Any],
                          per_mod_X_val: dict[str, pd.DataFrame], y_val: np.ndarray,
                          classes_: np.ndarray, combiner: str = "soft_vote",
                          seed: int = DEFAULT_SEED):
    """Fit the chosen decision-level combiner against val predictions."""
    if combiner == "soft_vote":
        # Per-modality val macro-F1 -> weight (fallback: equal).
        from sklearn.metrics import f1_score
        weights: dict[str, float] = {}
        for m, est in per_mod_est.items():
            try:
                pred = est.predict(per_mod_X_val.get(m, pd.DataFrame()))
                weights[m] = float(f1_score(y_val, pred, average="macro",
                                             zero_division=0)) + 1e-6
            except Exception:
                weights[m] = 1.0
        return SoftVoteCombiner(classes_=classes_, weights=weights)
    if combiner == "stacking_lr":
        comb = StackingLRCombiner(classes_=classes_, seed=seed)
        comb.fit(per_mod_X_val, per_mod_est, y_val)
        return comb
    raise ValueError(f"unknown combiner {combiner!r}")
'''


# ─────────────────────── 10. code-helpers-metrics ──────────────────────
CODE_HELPERS_METRICS = '''from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    balanced_accuracy_score, confusion_matrix, cohen_kappa_score,
    roc_auc_score, average_precision_score, top_k_accuracy_score,
)


def score_multiclass(y_true: np.ndarray, y_pred: np.ndarray,
                     y_proba: np.ndarray | None, labels: list[str]
                     ) -> dict:
    """Compute the full metrics bundle in {machine, display} dual-key shape."""
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    present = sorted(set(y_true) | set(y_pred))
    n = int(len(y_true))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0

    per_class: dict[str, dict] = {}
    f1_vec = f1_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    prec_vec = precision_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    rec_vec = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    for i, c in enumerate(present):
        per_class[str(c)] = {
            "f1":        _dual(float(f1_vec[i]),   f"{float(f1_vec[i]):.3f}"),
            "precision": _dual(float(prec_vec[i]), f"{float(prec_vec[i]):.3f}"),
            "recall":    _dual(float(rec_vec[i]),  f"{float(rec_vec[i]):.3f}"),
        }

    cm = confusion_matrix(y_true, y_pred, labels=present).astype(int)
    cm_df = pd.DataFrame(cm, index=present, columns=present)

    auc_ovr_macro = None; pr_auc_macro = None; top2 = None
    if y_proba is not None and len(set(y_true)) > 1 and y_proba.shape[0] == n:
        try:
            auc_ovr_macro = float(roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro",
                labels=sorted(set(y_true) | set(labels)),
            ))
        except Exception:
            auc_ovr_macro = None
        try:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_true, classes=sorted(set(y_true) | set(labels)))
            pr_auc_macro = float(average_precision_score(y_bin, y_proba, average="macro"))
        except Exception:
            pr_auc_macro = None
        try:
            if y_proba.shape[1] >= 2:
                top2 = float(top_k_accuracy_score(
                    y_true, y_proba, k=2,
                    labels=sorted(set(y_true) | set(labels)),
                ))
        except Exception:
            top2 = None

    return {
        "n_samples":        _dual(n, f"{n}"),
        "macro_f1":         _dual(macro_f1,  f"{macro_f1:.3f}"),
        "micro_f1":         _dual(micro_f1,  f"{micro_f1:.3f}"),
        "macro_precision":  _dual(macro_prec, f"{macro_prec:.3f}"),
        "macro_recall":     _dual(macro_rec,  f"{macro_rec:.3f}"),
        "accuracy":         _dual(acc,       f"{acc:.3f}"),
        "balanced_accuracy":_dual(bal_acc,   f"{bal_acc:.3f}"),
        "cohen_kappa":      _dual(kappa,     f"{kappa:.3f}"),
        "top2_accuracy":    _dual(top2 if top2 is not None else float("nan"),
                                  f"{top2:.3f}" if top2 is not None else "n/a"),
        "auc_ovr_macro":    _dual(auc_ovr_macro if auc_ovr_macro is not None else float("nan"),
                                  f"{auc_ovr_macro:.3f}" if auc_ovr_macro is not None else "n/a"),
        "pr_auc_macro":     _dual(pr_auc_macro if pr_auc_macro is not None else float("nan"),
                                  f"{pr_auc_macro:.3f}" if pr_auc_macro is not None else "n/a"),
        "per_class":        per_class,
        "confusion_matrix": cm_df.to_dict(),
        "labels_present":   list(present),
    }
'''


# ─────────────────────── 11. code-helpers-export ───────────────────────
CODE_HELPERS_EXPORT = '''import joblib


def export_onnx(estimator, n_features: int, path: Path) -> dict:
    """Convert a sklearn pipeline (and some wrappers) to ONNX.

    Returns a dict {status, path, bytes, reason}. On failure, status='skipped'
    with a human-readable reason rather than raising; the comparison report
    surfaces the gap.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        try:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType
        except Exception as ex:
            return {"status": "skipped", "path": str(path), "bytes": 0,
                    "reason": f"skl2onnx import failed: {ex!r}"}
        initial_type = [("input", FloatTensorType([None, int(n_features)]))]
        # skl2onnx registers shape calculators for sklearn.pipeline.Pipeline
        # by exact type check (`type(x) is Pipeline`), not isinstance. Our
        # pipelines are imblearn.pipeline.Pipeline (a subclass of sklearn's
        # Pipeline), so isinstance returns True but skl2onnx still rejects
        # them. Unwrap into a vanilla sklearn.Pipeline first, dropping any
        # oversampler steps (no-ops at predict time anyway).
        est_to_convert = estimator
        try:
            from sklearn.pipeline import Pipeline as SKPipe
            if hasattr(estimator, "steps") and type(estimator) is not SKPipe:
                pred_steps = [(n, s) for (n, s) in estimator.steps
                              if hasattr(s, "transform") or hasattr(s, "predict")
                              or hasattr(s, "predict_proba")]
                est_to_convert = SKPipe(steps=pred_steps)
        except Exception:
            pass
        try:
            onnx_model = convert_sklearn(est_to_convert, initial_types=initial_type,
                                          target_opset=17)
        except Exception as ex:
            # Some families (KMeans wrapper, IF-OvR) aren't natively
            # registered with skl2onnx; record as skipped rather than error.
            return {"status": "skipped", "path": str(path), "bytes": 0,
                    "reason": f"convert failed: {ex!r}"}
        tmp.write_bytes(onnx_model.SerializeToString())
        os.replace(tmp, path)
        return {"status": "ok", "path": str(path),
                "bytes": int(path.stat().st_size), "reason": ""}
    except Exception as ex:
        return {"status": "error", "path": str(path), "bytes": 0,
                "reason": f"{ex!r}"}


def equivalence_check(estimator, onnx_path: Path, X_sample: np.ndarray,
                      tol: float = DEFAULT_CORR_TOL) -> dict:
    """Compare ONNX predict_proba against native predict_proba on X_sample.

    Returns {status, max_abs_diff}. status='ok' when within tol, 'warn' when
    exceeded, 'skipped' when ONNX path missing or onnxruntime unavailable.
    """
    if not onnx_path.exists() or onnx_path.stat().st_size == 0:
        return {"status": "skipped", "max_abs_diff": float("nan"),
                "reason": "onnx missing"}
    try:
        import onnxruntime as ort
    except Exception as ex:
        return {"status": "skipped", "max_abs_diff": float("nan"),
                "reason": f"onnxruntime missing: {ex!r}"}
    try:
        sess = ort.InferenceSession(str(onnx_path), providers=_pick_ort_providers())
        native = estimator.predict_proba(X_sample) if hasattr(estimator, "predict_proba") \
                 else estimator.predict(X_sample).reshape(-1, 1)
        inp_name = sess.get_inputs()[0].name
        outs = sess.run(None, {inp_name: np.asarray(X_sample, dtype=np.float32)})
        # skl2onnx convention: outputs = [labels, probabilities].
        onnx_proba = None
        for o in outs:
            if isinstance(o, np.ndarray) and o.ndim == 2:
                onnx_proba = o
                break
            if isinstance(o, list) and o and isinstance(o[0], dict):
                keys = sorted({k for row in o for k in row.keys()})
                onnx_proba = np.array([[float(row.get(k, 0.0)) for k in keys] for row in o])
                break
        if onnx_proba is None:
            return {"status": "skipped", "max_abs_diff": float("nan"),
                    "reason": "no proba output found"}
        m = min(onnx_proba.shape[1], native.shape[1]) if native.ndim == 2 else 1
        diff = float(np.max(np.abs(onnx_proba[:, :m] - native[:, :m])))
        return {"status": "ok" if diff < tol else "warn",
                "max_abs_diff": diff, "reason": ""}
    except Exception as ex:
        return {"status": "skipped", "max_abs_diff": float("nan"),
                "reason": f"{ex!r}"}


def latency_bench(onnx_path: Path, X_sample: np.ndarray,
                  n: int = DEFAULT_LATENCY_BENCH_N) -> dict:
    """Mean + p95 single-row latency over n calls."""
    import time
    if not onnx_path.exists() or onnx_path.stat().st_size == 0:
        return {"status": "skipped", "mean_ms": float("nan"), "p95_ms": float("nan"),
                "n": 0, "reason": "onnx missing"}
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=_pick_ort_providers())
        inp_name = sess.get_inputs()[0].name
        X = np.asarray(X_sample[:1], dtype=np.float32)
        # warmup
        for _ in range(5):
            sess.run(None, {inp_name: X})
        times = []
        for _ in range(int(n)):
            t0 = time.perf_counter()
            sess.run(None, {inp_name: X})
            times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.asarray(times)
        return {"status": "ok", "mean_ms": float(arr.mean()),
                "p95_ms": float(np.percentile(arr, 95)), "n": int(n)}
    except Exception as ex:
        return {"status": "skipped", "mean_ms": float("nan"), "p95_ms": float("nan"),
                "n": 0, "reason": f"{ex!r}"}
'''


# ─────────────────────── 12. code-helpers-viz ──────────────────────────
CODE_HELPERS_VIZ = '''import plotly.graph_objects as go
import plotly.express as px


def fig_to_div(fig: go.Figure, *, full_html: bool = False) -> str:
    return fig.to_html(include_plotlyjs="cdn" if full_html else False,
                       full_html=full_html, default_width="100%")


def fig_save_standalone(fig: go.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(fig.to_html(include_plotlyjs="cdn", full_html=True), encoding="utf-8")
    os.replace(tmp, path)


def fig_dashboard(metrics_rows: list[dict]) -> go.Figure:
    """Small-multiples: macro-F1 per (family, strategy, window)."""
    fig = go.Figure()
    if not metrics_rows:
        fig.add_annotation(text="(no metrics yet)", showarrow=False, x=0.5, y=0.5)
        return fig
    df = pd.DataFrame(metrics_rows)
    df["key"] = df["family"] + " / " + df["strategy"] + " / " + df["window"].astype(str) + "s"
    df = df.sort_values("val_macro_f1", ascending=False)
    fig.add_trace(go.Bar(x=df["key"], y=df["val_macro_f1"], name="val macro-F1",
                         marker_color="#2a9d8f"))
    fig.add_trace(go.Bar(x=df["key"], y=df["test_macro_f1"], name="test macro-F1",
                         marker_color="#e76f51"))
    fig.update_layout(title="Macro-F1 by family / strategy / window",
                      barmode="group", height=560,
                      xaxis_tickangle=-45,
                      margin=dict(l=60, r=20, t=60, b=180))
    return fig


def fig_confusion(cm: pd.DataFrame, title: str = "Confusion matrix") -> go.Figure:
    if cm is None or cm.empty:
        f = go.Figure()
        f.add_annotation(text="(no confusion matrix)", showarrow=False, x=0.5, y=0.5)
        return f
    fig = px.imshow(cm.values, x=list(cm.columns), y=list(cm.index),
                    color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(title=title, xaxis_title="predicted", yaxis_title="true",
                      height=540, margin=dict(l=100, r=20, t=60, b=100))
    return fig


def fig_per_class_f1(metrics_rows: list[dict]) -> go.Figure:
    fig = go.Figure()
    if not metrics_rows:
        fig.add_annotation(text="(no per-class f1 yet)", showarrow=False, x=0.5, y=0.5)
        return fig
    df = pd.DataFrame(metrics_rows)
    fig.add_trace(go.Bar(x=df["class"], y=df["f1"],
                          marker_color="#264653"))
    fig.update_layout(title="Per-class F1 (best FLF model)", yaxis=dict(range=[0, 1]),
                      height=420)
    return fig


def fig_hpo_scatter(cv_results_df: pd.DataFrame, title: str) -> go.Figure:
    f = go.Figure()
    if cv_results_df is None or cv_results_df.empty:
        f.add_annotation(text="(no HPO data)", showarrow=False, x=0.5, y=0.5)
        return f
    x = cv_results_df.get("mean_fit_time", pd.Series([np.nan] * len(cv_results_df)))
    y = cv_results_df.get("mean_test_score", pd.Series([np.nan] * len(cv_results_df)))
    f.add_trace(go.Scatter(x=x, y=y, mode="markers",
                            marker=dict(size=9, color="#2a9d8f"),
                            text=[str(p) for p in cv_results_df.get("params", [])]))
    f.update_layout(title=title, xaxis_title="mean fit time (s)",
                    yaxis_title="mean val score",
                    height=420, margin=dict(l=60, r=20, t=60, b=60))
    return f


def fig_size_latency(edge_df: pd.DataFrame) -> go.Figure:
    f = go.Figure()
    if edge_df is None or edge_df.empty:
        f.add_annotation(text="(no edge exports)", showarrow=False, x=0.5, y=0.5)
        return f
    df = edge_df.copy()
    df["label"] = df["family"] + "/" + df["strategy"] + "/" + df["window"].astype(str) + "s"
    f.add_trace(go.Scatter(x=df["size_kb"], y=df["latency_ms_mean"],
                            mode="markers+text", text=df["label"],
                            textposition="top center",
                            marker=dict(size=12, color="#e76f51")))
    f.update_layout(title="Edge export: size vs latency",
                    xaxis_title="size (KB)", yaxis_title="mean latency (ms)",
                    height=520, margin=dict(l=60, r=20, t=60, b=60))
    return f
'''


# ─────────────────────── 13. code-helpers-report ───────────────────────
CODE_HELPERS_REPORT = '''import jinja2

REPORT_TEMPLATE = jinja2.Template("""
<!doctype html><html><head><meta charset="utf-8">
<title>M8a Classification report - {{ run_id }}</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 1280px; margin: 1em auto; padding: 0 1em; }
  h1, h2, h3 { color: #2c3e50; }
  table { border-collapse: collapse; margin: 1em 0; font-size: 0.9em; }
  th, td { border: 1px solid #ccc; padding: 4px 8px; }
  th { background: #f5f5f5; }
  .meta { color: #666; font-size: 0.9em; }
  .section { margin: 2em 0; padding-top: 1em; border-top: 2px solid #eee; }
  .figure { margin: 1em 0; }
  .pill-ok  { color: #2e7d32; font-weight: 600; }
  .pill-warn { color: #e65100; font-weight: 600; }
</style></head><body>
<h1>M8a Classification report</h1>
<div class="meta">
  <b>Run:</b> {{ run_id }} &nbsp; | &nbsp;
  <b>Model ID:</b> {{ model_id }} &nbsp; | &nbsp;
  <b>Created:</b> {{ created_at }} &nbsp; | &nbsp;
  <b>Elapsed:</b> {{ elapsed_s|round(2) }} s
</div>

<div class="section">
  <h2>Summary</h2>
  <table>
  <tr><th>Families</th><td>{{ families|join(", ") }}</td></tr>
  <tr><th>Strategies</th><td>{{ strategies|join(", ") }}</td></tr>
  <tr><th>Windows</th><td>{{ windows|join(", ") }}</td></tr>
  <tr><th>Train / Val / Test rows</th><td>{{ n_train }} / {{ n_val }} / {{ n_test }}</td></tr>
  <tr><th>SMOTE strategy</th><td>{{ smote.strategy }} (sampling={{ smote.sampling_strategy }}, k={{ smote.k_neighbors }})</td></tr>
  </table>
</div>

<div class="section">
  <h2>Macro-F1 dashboard</h2>
  <div class="figure">{{ fig_dashboard|safe }}</div>
</div>

<div class="section">
  <h2>Best-per-family confusion matrix (FLF)</h2>
  <div class="figure">{{ fig_confusion|safe }}</div>
</div>

<div class="section">
  <h2>Per-class F1 (best FLF model)</h2>
  <div class="figure">{{ fig_per_class_f1|safe }}</div>
</div>

<div class="section">
  <h2>Edge export — size vs latency</h2>
  <div class="figure">{{ fig_size_latency|safe }}</div>
  <p class="meta">Target budget: size &lt; 50 MB, mean latency &lt; 100 ms. Rows above budget appear in the size/latency table.</p>
</div>

<div class="section">
  <h2>All metrics</h2>
  <table>
    <tr><th>family</th><th>strategy</th><th>window</th><th>val macro-F1</th><th>test macro-F1</th><th>accuracy</th><th>HPO</th></tr>
    {% for r in metrics_rows %}
    <tr>
      <td>{{ r.family }}</td><td>{{ r.strategy }}</td><td>{{ r.window }}</td>
      <td>{{ "%.3f"|format(r.val_macro_f1) }}</td>
      <td>{{ "%.3f"|format(r.test_macro_f1) }}</td>
      <td>{{ "%.3f"|format(r.accuracy) }}</td>
      <td>{{ r.hpo_status }}</td>
    </tr>
    {% endfor %}
  </table>
</div>

</body></html>
""")


def render_m8a_report(*, run_id: str, model_id: str, created_at: str, elapsed_s: float,
                     families: list[str], strategies: list[str], windows: list[int],
                     n_train: int, n_val: int, n_test: int, smote: dict,
                     metrics_rows: list[dict], fig_dashboard_html: str,
                     fig_confusion_html: str, fig_per_class_f1_html: str,
                     fig_size_latency_html: str) -> str:
    return REPORT_TEMPLATE.render(
        run_id=run_id, model_id=model_id, created_at=created_at, elapsed_s=elapsed_s,
        families=families, strategies=strategies, windows=windows,
        n_train=n_train, n_val=n_val, n_test=n_test, smote=smote,
        metrics_rows=metrics_rows,
        fig_dashboard=fig_dashboard_html, fig_confusion=fig_confusion_html,
        fig_per_class_f1=fig_per_class_f1_html, fig_size_latency=fig_size_latency_html,
    )
'''


# ────────────────────────────── 14. md-menu ────────────────────────────
MD_MENU = """## Run M8a

Pick a run that already has M7 `features/FE-*/` overlays for every user you want scored. Toggle the families / strategies / windows you want trained and (optionally) enable a SMOTE variant inside the Advanced accordion."""


# ─────────────────────────── 15. code-menu ─────────────────────────────
CODE_MENU = '''import ipywidgets as widgets
from IPython.display import HTML, display, clear_output

_run_candidates = sorted(
    [p.name for p in RUNS_ROOT.iterdir()
     if p.is_dir() and p.name.startswith("RUN-")],
    reverse=True,
) if RUNS_ROOT.exists() else []

run_dd = widgets.Dropdown(
    options=_run_candidates or ["(no runs found)"],
    value=_run_candidates[0] if _run_candidates else "(no runs found)",
    description="Run:",
    layout=widgets.Layout(width="450px"),
)
windows_sel = widgets.SelectMultiple(
    options=[("15 s", 15), ("30 s", 30)],
    value=(15, 30),
    description="Windows:",
    layout=widgets.Layout(width="240px", height="60px"),
)
family_sel = widgets.SelectMultiple(
    options=DEFAULT_TOP_FAMILIES, value=tuple(DEFAULT_TOP_FAMILIES),
    description="Families:", layout=widgets.Layout(width="280px", height="180px"),
)
strategy_sel = widgets.SelectMultiple(
    options=DEFAULT_STRATEGIES, value=tuple(DEFAULT_STRATEGIES),
    description="Strategy:", layout=widgets.Layout(width="280px", height="80px"),
)
combiner_rb = widgets.RadioButtons(
    options=[("soft vote (default)", "soft_vote"), ("stacking (LogReg)", "stacking_lr")],
    value="soft_vote",
    description="DLF combiner:",
)
seed_tx = widgets.IntText(value=DEFAULT_SEED, description="seed:",
                           layout=widgets.Layout(width="200px"))
n_iter_tx = widgets.IntText(value=DEFAULT_N_ITER_HPO, description="HPO n_iter:",
                             layout=widgets.Layout(width="220px"))
cv_tx = widgets.IntText(value=DEFAULT_CV_FOLDS, description="CV folds:",
                         layout=widgets.Layout(width="200px"))
quantize_cb = widgets.Checkbox(value=False, description="INT8 quantize ONNX")

smote_rb = widgets.RadioButtons(
    options=[("none (default)", "none"), ("smote", "smote"),
             ("borderline", "borderline"), ("adasyn", "adasyn"),
             ("random_over", "random_over")],
    value=DEFAULT_SMOTE_STRATEGY,
    description="SMOTE:",
)
smote_sampling_dd = widgets.Dropdown(
    options=["not majority", "auto", "minority", "all"],
    value=DEFAULT_SMOTE_SAMPLING,
    description="sampling:", layout=widgets.Layout(width="260px"),
)
smote_k_tx = widgets.IntText(value=DEFAULT_SMOTE_K, description="k_neighbors:",
                              layout=widgets.Layout(width="220px"))
smote_box = widgets.VBox([smote_rb, smote_sampling_dd, smote_k_tx])

adv_accordion = widgets.Accordion(children=[
    widgets.VBox([seed_tx, n_iter_tx, cv_tx, combiner_rb, quantize_cb]),
    smote_box,
])
adv_accordion.set_title(0, "Advanced")
adv_accordion.set_title(1, "SMOTE (imbalance handling)")
adv_accordion.selected_index = None

submit_btn = widgets.Button(description="Run M8a", button_style="primary", icon="play")
skip_btn   = widgets.Button(description="Skip M8a", button_style="warning", icon="forward")
menu_out   = widgets.Output()


def _on_submit(_):
    with menu_out:
        clear_output()
        try:
            global M8A_MODE, M8A_RUN_ID, M8A_WINDOWS, M8A_FAMILIES, M8A_STRATEGIES
            global M8A_DLF_COMBINER, M8A_SEED, M8A_N_ITER_HPO, M8A_CV_FOLDS
            global M8A_QUANTIZE, M8A_SMOTE
            M8A_MODE = "run"
            M8A_RUN_ID = run_dd.value
            M8A_WINDOWS = list(windows_sel.value) or list(WINDOW_CHOICES)
            M8A_FAMILIES = list(family_sel.value) or list(DEFAULT_TOP_FAMILIES)
            M8A_STRATEGIES = list(strategy_sel.value) or list(DEFAULT_STRATEGIES)
            M8A_DLF_COMBINER = str(combiner_rb.value)
            M8A_SEED = int(seed_tx.value)
            M8A_N_ITER_HPO = int(n_iter_tx.value)
            M8A_CV_FOLDS = int(cv_tx.value)
            M8A_QUANTIZE = bool(quantize_cb.value)
            M8A_SMOTE = {"strategy": smote_rb.value,
                          "sampling_strategy": smote_sampling_dd.value,
                          "k_neighbors": int(smote_k_tx.value)}
            print(f"M8A_RUN_ID   = {M8A_RUN_ID}")
            print(f"windows      = {M8A_WINDOWS}")
            print(f"families     = {M8A_FAMILIES}")
            print(f"strategies   = {M8A_STRATEGIES}")
            print(f"DLF combiner = {M8A_DLF_COMBINER}")
            print(f"SMOTE        = {M8A_SMOTE}")
        except Exception as e:
            print(f"error: {e}")


def _on_skip(_):
    with menu_out:
        clear_output()
        global M8A_MODE
        M8A_MODE = "skip"
        print("M8a skipped.")


submit_btn.on_click(_on_submit)
skip_btn.on_click(_on_skip)

display(
    run_dd, windows_sel, family_sel, strategy_sel,
    adv_accordion, widgets.HBox([submit_btn, skip_btn]), menu_out,
)
'''


# ─────────────────────── 16. code-menu-fallback ────────────────────────
CODE_MENU_FALLBACK = '''def _count_eligible_users_m8a(run_path: Path) -> int:
    if not run_path.exists():
        return 0
    n = 0
    for ud in run_path.iterdir():
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        fe_root = ud / "features"
        if not fe_root.exists():
            continue
        fe_dirs = sorted(fe_root.glob("FE-*"))
        if not fe_dirs:
            continue
        latest = fe_dirs[-1]
        # Need fusion parquets for at least one window.
        ok = False
        for w in WINDOW_CHOICES:
            fl = latest / "fusion" / f"feature_level_{w}s.parquet"
            if fl.exists() and fl.stat().st_size > 0:
                ok = True
                break
        if ok:
            n += 1
    return n


if globals().get("M8A_MODE") == "skip":
    M8A_SKIPPED = True
    print("M8a skipped by researcher.")
elif globals().get("M8A_MODE") is None:
    chosen = None
    for cand in _run_candidates:
        if _count_eligible_users_m8a(RUNS_ROOT / cand) >= MIN_USERS_FOR_M8A:
            chosen = cand
            break
    if chosen is None:
        M8A_SKIPPED = True
        print("M8a headless fallback: no run on disk has M7 features/FE-* fusion "
              "parquets; skipping. Run M7 first.")
    else:
        # Headless fallback runs a deliberately *light* config so the
        # 9-notebook headless check completes in reasonable time. The
        # interactive widget keeps the full default set.
        M8A_MODE = "run"
        M8A_RUN_ID = chosen
        M8A_WINDOWS = [WINDOW_CHOICES[0]]
        M8A_FAMILIES = ["DecisionTree", "LogReg"]
        M8A_STRATEGIES = ["feature_level"]
        M8A_DLF_COMBINER = DEFAULT_DLF_COMBINER
        M8A_SEED = DEFAULT_SEED
        M8A_N_ITER_HPO = 2
        M8A_CV_FOLDS = 2
        M8A_QUANTIZE = False
        M8A_SMOTE = {"strategy": "none",
                      "sampling_strategy": DEFAULT_SMOTE_SAMPLING,
                      "k_neighbors": DEFAULT_SMOTE_K}
        M8A_SKIPPED = False
        print(f"M8a menu not submitted - light headless fallback on {M8A_RUN_ID}.")
else:
    M8A_SKIPPED = False
    print(f"using M8A_RUN_ID={M8A_RUN_ID}")
'''


# ─────────────────────────── 17. code-load ─────────────────────────────
CODE_LOAD = '''if M8A_SKIPPED:
    print("(code-load skipped - M8a not running.)")
    run_folder: Path | None = None
    features_by_window: dict[int, pd.DataFrame] = {}
    decision_level_by_window: dict[int, dict[str, pd.DataFrame]] = {}
    fe_ids_by_user: dict[str, str] = {}
else:
    run_folder = RUNS_ROOT / M8A_RUN_ID
    if not run_folder.exists():
        raise RuntimeError(f"run folder not found: {run_folder}")

    # Track per-user FE-id so the manifest records which M7 overlay fed each user.
    fe_ids_by_user = {}
    for ud in sorted(run_folder.iterdir()):
        if ud.is_dir() and ud.name.startswith("user_"):
            fe = _latest_fe_id(ud)
            if fe:
                fe_ids_by_user[ud.name] = fe

    features_by_window = {}
    decision_level_by_window = {}
    for w in M8A_WINDOWS:
        features_by_window[int(w)] = load_feature_level(run_folder, int(w))
        decision_level_by_window[int(w)] = load_decision_level(run_folder, int(w))
        fl = features_by_window[int(w)]
        print(f"w={w}s feature-level rows: {len(fl)}  "
              f"(modalities: {sorted(decision_level_by_window[int(w)].keys())})")
'''


# ────────────────────────── 18. code-eligibility ───────────────────────
CODE_ELIGIBILITY = '''if M8A_SKIPPED or not features_by_window:
    print("(code-eligibility skipped.)")
else:
    rows = []
    for w, df in features_by_window.items():
        if df.empty:
            rows.append({"window": w, "n_train": 0, "n_val": 0, "n_test": 0,
                          "n_classes_train": 0})
            continue
        rows.append({
            "window":  w,
            "n_train": int((df["partition"] == "train").sum()),
            "n_val":   int((df["partition"] == "val").sum()),
            "n_test":  int((df["partition"] == "test").sum()),
            "n_classes_train": int(df[df["partition"] == "train"]["target_label"].nunique()),
        })
    elig_df = pd.DataFrame(rows)
    display(elig_df)
'''


# ─────────────────────────── 19. code-train-flf ────────────────────────
CODE_TRAIN_FLF = '''_metrics_rows: list[dict] = []
_flf_models: dict[tuple[str, int], Any] = {}
_flf_hpo: dict[tuple[str, int], pd.DataFrame] = {}
_flf_hpo_info: dict[tuple[str, int], dict] = {}
_smote_stats_log: dict[str, dict] = {}

if M8A_SKIPPED or "feature_level" not in M8A_STRATEGIES:
    print("(code-train-flf skipped.)")
else:
    smote_cfg = SmoteConfig(strategy=M8A_SMOTE.get("strategy", "none"),
                            sampling_strategy=M8A_SMOTE.get("sampling_strategy", "not majority"),
                            k_neighbors=int(M8A_SMOTE.get("k_neighbors", 5)),
                            seed=int(M8A_SEED))

    for w, df in features_by_window.items():
        if df.empty:
            print(f"w={w}: no FLF rows, skipping")
            continue
        X_all, y_all = xy_split(df)
        tr = partition_mask(df, "train")
        va = partition_mask(df, "val")
        te = partition_mask(df, "test")
        if tr.sum() == 0:
            print(f"w={w}: no train rows; skipping FLF.")
            continue

        X_tr, y_tr = X_all.loc[tr].reset_index(drop=True), y_all.loc[tr].to_numpy()
        X_va, y_va = X_all.loc[va].reset_index(drop=True), y_all.loc[va].to_numpy()
        X_te, y_te = X_all.loc[te].reset_index(drop=True), y_all.loc[te].to_numpy()

        for family in M8A_FAMILIES:
            if family == "XGBoost" and not HAS_XGB:
                print(f"w={w} {family}: xgboost not available, skipping")
                continue
            # XGBoost needs integer labels; use a LabelEncoder wrap via a tiny shim:
            # the simpler route is to let XGB handle strings via LabelEncoder outside.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if family == "XGBoost":
                        le = LabelEncoder()
                        y_tr_enc = le.fit_transform(y_tr)
                        best, cv_df, info = tune(family, X_tr, y_tr_enc,
                                                 smote_cfg=smote_cfg if family in SUPERVISED_FAMILIES else None,
                                                 n_iter=int(M8A_N_ITER_HPO),
                                                 cv_folds=int(M8A_CV_FOLDS),
                                                 seed=int(M8A_SEED))
                        # Wrap a predict/predict_proba that maps back to strings.
                        class _XGBStrWrap:
                            def __init__(self, inner, le):
                                self.inner = inner
                                self.le = le
                                self.classes_ = np.array(list(le.classes_))
                            def predict(self, X):
                                return self.le.inverse_transform(self.inner.predict(X))
                            def predict_proba(self, X):
                                return self.inner.predict_proba(X)
                        fitted = _XGBStrWrap(best, le)
                    else:
                        best, cv_df, info = tune(
                            family, X_tr, y_tr,
                            smote_cfg=smote_cfg if family in SUPERVISED_FAMILIES else None,
                            n_iter=int(M8A_N_ITER_HPO),
                            cv_folds=int(M8A_CV_FOLDS),
                            seed=int(M8A_SEED),
                        )
                        fitted = best
            except Exception as ex:
                print(f"w={w} {family}: training failed ({ex!r}); skipping")
                continue

            # Score val + test.
            try:
                y_pred_va = fitted.predict(X_va) if len(X_va) else np.array([], dtype=object)
                y_proba_va = fitted.predict_proba(X_va) if len(X_va) and hasattr(fitted, "predict_proba") else None
            except Exception:
                y_pred_va = np.array([], dtype=object); y_proba_va = None
            try:
                y_pred_te = fitted.predict(X_te) if len(X_te) else np.array([], dtype=object)
                y_proba_te = fitted.predict_proba(X_te) if len(X_te) and hasattr(fitted, "predict_proba") else None
            except Exception:
                y_pred_te = np.array([], dtype=object); y_proba_te = None

            val_metrics = (score_multiclass(y_va, y_pred_va, y_proba_va, EMOTION_LABELS)
                           if len(y_va) else {"macro_f1": _dual(float("nan"), "n/a")})
            test_metrics = (score_multiclass(y_te, y_pred_te, y_proba_te, EMOTION_LABELS)
                            if len(y_te) else {"macro_f1": _dual(float("nan"), "n/a")})

            _flf_models[(family, int(w))] = fitted
            _flf_hpo[(family, int(w))] = cv_df
            _flf_hpo_info[(family, int(w))] = info
            _metrics_rows.append({
                "family":   family,
                "strategy": "feature_level",
                "window":   int(w),
                "val_macro_f1":  float(val_metrics.get("macro_f1", {}).get("machine", float("nan"))),
                "test_macro_f1": float(test_metrics.get("macro_f1", {}).get("machine", float("nan"))),
                "accuracy":      float(val_metrics.get("accuracy", {}).get("machine", float("nan"))),
                "hpo_status":    "skipped" if info.get("hpo_skipped") else f"n_iter={info.get('n_iter_used', 0)}",
                "val_metrics":   val_metrics,
                "test_metrics":  test_metrics,
            })
            print(f"w={w}s FLF {family}: val_macro_f1={_metrics_rows[-1]['val_macro_f1']:.3f}  "
                  f"test_macro_f1={_metrics_rows[-1]['test_macro_f1']:.3f}")
'''


# ─────────────────────────── 20. code-train-dlf ────────────────────────
CODE_TRAIN_DLF = '''_dlf_models: dict[tuple[str, int], dict[str, Any]] = {}
_dlf_combiner: dict[tuple[str, int], Any] = {}

if M8A_SKIPPED or "decision_level" not in M8A_STRATEGIES:
    print("(code-train-dlf skipped.)")
else:
    smote_cfg = SmoteConfig(strategy=M8A_SMOTE.get("strategy", "none"),
                            sampling_strategy=M8A_SMOTE.get("sampling_strategy", "not majority"),
                            k_neighbors=int(M8A_SMOTE.get("k_neighbors", 5)),
                            seed=int(M8A_SEED))
    for w, by_mod in decision_level_by_window.items():
        if not by_mod:
            print(f"w={w}: no DLF modalities, skipping")
            continue
        for family in M8A_FAMILIES:
            if family == "XGBoost" and not HAS_XGB:
                continue
            per_mod_est: dict[str, Any] = {}
            per_mod_X_tr: dict[str, pd.DataFrame] = {}
            per_mod_X_va: dict[str, pd.DataFrame] = {}
            per_mod_X_te: dict[str, pd.DataFrame] = {}
            y_tr_ref = None; y_va_ref = None; y_te_ref = None

            for mod, df in by_mod.items():
                if df.empty:
                    continue
                X_m, y_m = xy_split(df)
                tr = partition_mask(df, "train"); va = partition_mask(df, "val"); te = partition_mask(df, "test")
                if tr.sum() == 0:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if family == "XGBoost":
                            le = LabelEncoder()
                            y_tr_enc = le.fit_transform(y_m.loc[tr].to_numpy())
                            best, _cv_df, _info = tune(family, X_m.loc[tr].reset_index(drop=True),
                                                      y_tr_enc,
                                                      smote_cfg=smote_cfg,
                                                      n_iter=int(M8A_N_ITER_HPO),
                                                      cv_folds=int(M8A_CV_FOLDS),
                                                      seed=int(M8A_SEED))
                            class _XGBStrWrap2:
                                def __init__(self, inner, le):
                                    self.inner = inner; self.le = le
                                    self.classes_ = np.array(list(le.classes_))
                                def predict(self, X):
                                    return self.le.inverse_transform(self.inner.predict(X))
                                def predict_proba(self, X):
                                    return self.inner.predict_proba(X)
                            fitted = _XGBStrWrap2(best, le)
                        else:
                            best, _cv_df, _info = tune(
                                family, X_m.loc[tr].reset_index(drop=True),
                                y_m.loc[tr].to_numpy(),
                                smote_cfg=smote_cfg if family in SUPERVISED_FAMILIES else None,
                                n_iter=int(M8A_N_ITER_HPO),
                                cv_folds=int(M8A_CV_FOLDS),
                                seed=int(M8A_SEED),
                            )
                            fitted = best
                except Exception as ex:
                    print(f"w={w} {family} DLF/{mod}: failed ({ex!r})")
                    continue
                per_mod_est[mod] = fitted
                per_mod_X_tr[mod] = X_m.loc[tr].reset_index(drop=True)
                per_mod_X_va[mod] = X_m.loc[va].reset_index(drop=True) if va.sum() else pd.DataFrame(columns=X_m.columns)
                per_mod_X_te[mod] = X_m.loc[te].reset_index(drop=True) if te.sum() else pd.DataFrame(columns=X_m.columns)
                if y_tr_ref is None:
                    y_tr_ref = y_m.loc[tr].to_numpy()
                    y_va_ref = y_m.loc[va].to_numpy() if va.sum() else np.array([], dtype=object)
                    y_te_ref = y_m.loc[te].to_numpy() if te.sum() else np.array([], dtype=object)

            if not per_mod_est or y_va_ref is None:
                continue

            classes_axis = np.array(sorted(set().union(*[set(getattr(e, "classes_", [])) for e in per_mod_est.values()])))
            combiner = train_decision_fusion(
                per_mod_est, per_mod_X_va, y_va_ref, classes_=classes_axis,
                combiner=M8A_DLF_COMBINER, seed=int(M8A_SEED),
            )
            _dlf_models[(family, int(w))] = per_mod_est
            _dlf_combiner[(family, int(w))] = combiner

            y_pred_va = combiner.predict(per_mod_X_va, per_mod_est) if len(y_va_ref) else np.array([], dtype=object)
            y_proba_va = combiner.predict_proba(per_mod_X_va, per_mod_est) if len(y_va_ref) else None
            y_pred_te = combiner.predict(per_mod_X_te, per_mod_est) if len(y_te_ref) else np.array([], dtype=object)
            y_proba_te = combiner.predict_proba(per_mod_X_te, per_mod_est) if len(y_te_ref) else None

            val_metrics = (score_multiclass(y_va_ref, y_pred_va, y_proba_va, EMOTION_LABELS)
                           if len(y_va_ref) else {"macro_f1": _dual(float("nan"), "n/a")})
            test_metrics = (score_multiclass(y_te_ref, y_pred_te, y_proba_te, EMOTION_LABELS)
                            if len(y_te_ref) else {"macro_f1": _dual(float("nan"), "n/a")})

            _metrics_rows.append({
                "family":   family,
                "strategy": "decision_level",
                "window":   int(w),
                "val_macro_f1":  float(val_metrics.get("macro_f1", {}).get("machine", float("nan"))),
                "test_macro_f1": float(test_metrics.get("macro_f1", {}).get("machine", float("nan"))),
                "accuracy":      float(val_metrics.get("accuracy", {}).get("machine", float("nan"))),
                "hpo_status":    "per_modality",
                "val_metrics":   val_metrics,
                "test_metrics":  test_metrics,
                "modalities":    list(per_mod_est.keys()),
            })
            print(f"w={w}s DLF {family} (combiner={M8A_DLF_COMBINER}): "
                  f"val_macro_f1={_metrics_rows[-1]['val_macro_f1']:.3f}")
'''


# ──────────────────────── 21. code-train-per-modality ──────────────────
CODE_TRAIN_PER_MOD = '''_per_mod_models: dict[tuple[str, int, str], Any] = {}

if M8A_SKIPPED or "per_modality" not in M8A_STRATEGIES:
    print("(code-train-per-modality skipped.)")
else:
    smote_cfg = SmoteConfig(strategy=M8A_SMOTE.get("strategy", "none"),
                            sampling_strategy=M8A_SMOTE.get("sampling_strategy", "not majority"),
                            k_neighbors=int(M8A_SMOTE.get("k_neighbors", 5)),
                            seed=int(M8A_SEED))
    for w, by_mod in decision_level_by_window.items():
        for mod, df in by_mod.items():
            if df.empty:
                continue
            X_m, y_m = xy_split(df)
            tr = partition_mask(df, "train"); va = partition_mask(df, "val"); te = partition_mask(df, "test")
            if tr.sum() == 0:
                continue
            for family in M8A_FAMILIES:
                if family == "XGBoost" and not HAS_XGB:
                    continue
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        if family == "XGBoost":
                            le = LabelEncoder()
                            y_tr_enc = le.fit_transform(y_m.loc[tr].to_numpy())
                            best, _cv_df, _info = tune(family, X_m.loc[tr].reset_index(drop=True),
                                                      y_tr_enc, smote_cfg=smote_cfg,
                                                      n_iter=int(M8A_N_ITER_HPO),
                                                      cv_folds=int(M8A_CV_FOLDS),
                                                      seed=int(M8A_SEED))
                            class _XGBStrWrap3:
                                def __init__(self, inner, le):
                                    self.inner = inner; self.le = le
                                    self.classes_ = np.array(list(le.classes_))
                                def predict(self, X):
                                    return self.le.inverse_transform(self.inner.predict(X))
                                def predict_proba(self, X):
                                    return self.inner.predict_proba(X)
                            fitted = _XGBStrWrap3(best, le)
                        else:
                            best, _cv_df, _info = tune(
                                family, X_m.loc[tr].reset_index(drop=True),
                                y_m.loc[tr].to_numpy(),
                                smote_cfg=smote_cfg if family in SUPERVISED_FAMILIES else None,
                                n_iter=int(M8A_N_ITER_HPO),
                                cv_folds=int(M8A_CV_FOLDS),
                                seed=int(M8A_SEED),
                            )
                            fitted = best
                except Exception as ex:
                    continue
                _per_mod_models[(family, int(w), mod)] = fitted
                # Score val for dashboard entry.
                try:
                    y_pred_va = fitted.predict(X_m.loc[va].reset_index(drop=True)) if va.sum() else np.array([], dtype=object)
                    y_proba_va = fitted.predict_proba(X_m.loc[va].reset_index(drop=True)) if va.sum() and hasattr(fitted, "predict_proba") else None
                    y_pred_te = fitted.predict(X_m.loc[te].reset_index(drop=True)) if te.sum() else np.array([], dtype=object)
                    y_proba_te = fitted.predict_proba(X_m.loc[te].reset_index(drop=True)) if te.sum() and hasattr(fitted, "predict_proba") else None
                except Exception:
                    y_pred_va = np.array([], dtype=object); y_proba_va = None
                    y_pred_te = np.array([], dtype=object); y_proba_te = None
                val_m = (score_multiclass(y_m.loc[va].to_numpy(), y_pred_va, y_proba_va, EMOTION_LABELS)
                         if va.sum() else {"macro_f1": _dual(float("nan"), "n/a")})
                test_m = (score_multiclass(y_m.loc[te].to_numpy(), y_pred_te, y_proba_te, EMOTION_LABELS)
                          if te.sum() else {"macro_f1": _dual(float("nan"), "n/a")})
                _metrics_rows.append({
                    "family":   family,
                    "strategy": f"per_modality/{mod}",
                    "window":   int(w),
                    "val_macro_f1":  float(val_m.get("macro_f1", {}).get("machine", float("nan"))),
                    "test_macro_f1": float(test_m.get("macro_f1", {}).get("machine", float("nan"))),
                    "accuracy":      float(val_m.get("accuracy", {}).get("machine", float("nan"))),
                    "hpo_status":    "default",
                    "val_metrics":   val_m,
                    "test_metrics":  test_m,
                    "modality":      mod,
                })
    print(f"per-modality models: {len(_per_mod_models)}")
'''


# ─────────────────────────── 22. code-edge-export ──────────────────────
CODE_EDGE_EXPORT = '''_edge_rows: list[dict] = []
_equivalence_log: dict[str, dict] = {}
_edge_artifacts: dict[tuple[str, str, int], Path] = {}

if M8A_SKIPPED:
    print("(code-edge-export skipped.)")
else:
    # Only export best-per-family FLF models (size/latency budget lives there).
    # Unsupervised wrappers (KMeans/GMM/IF) typically fail ONNX conversion;
    # we record those as skipped.
    for (family, w), est in _flf_models.items():
        df_ref = features_by_window.get(int(w), pd.DataFrame())
        if df_ref.empty:
            continue
        X_ref, _ = xy_split(df_ref)
        n_features = int(X_ref.shape[1])
        # For _XGBStrWrap, export the inner estimator directly via onnxmltools.
        exp_target = est
        exp_kind = "sklearn"
        if family == "XGBoost":
            inner = getattr(est, "inner", est)
            exp_target = inner
            exp_kind = "xgboost"

        model_key = f"{family}_feature_level_{w}s"
        onnx_path = Path()  # placeholder; set below
        # Export.
        try:
            if exp_kind == "sklearn":
                res = export_onnx(exp_target, n_features,
                                  Path(f"_M8A_TMP_/{model_key}.onnx"))
            else:
                # XGBoost via onnxmltools.
                try:
                    from onnxmltools.convert import convert_xgboost
                    from onnxconverter_common.data_types import FloatTensorType as _FTT
                    try:
                        from onnxmltools.convert.common.data_types import FloatTensorType as _FTT
                    except Exception:
                        pass
                    onnx_model = convert_xgboost(
                        exp_target,
                        initial_types=[("input", _FTT([None, n_features]))],
                        target_opset=17,
                    )
                    out_path = Path(f"_M8A_TMP_/{model_key}.onnx")
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = out_path.with_suffix(".onnx.tmp")
                    tmp.write_bytes(onnx_model.SerializeToString())
                    os.replace(tmp, out_path)
                    res = {"status": "ok", "path": str(out_path),
                           "bytes": int(out_path.stat().st_size), "reason": ""}
                except Exception as ex:
                    res = {"status": "skipped", "path": "",
                           "bytes": 0, "reason": f"xgboost->onnx failed: {ex!r}"}
        except Exception as ex:
            res = {"status": "error", "path": "", "bytes": 0, "reason": f"{ex!r}"}

        # Equivalence + latency bench.
        eq = {"status": "skipped", "max_abs_diff": float("nan"),
              "reason": "no onnx"}
        bench = {"status": "skipped", "mean_ms": float("nan"),
                 "p95_ms": float("nan"), "n": 0}
        if res["status"] == "ok" and res["path"]:
            # Use a 100-row sample for equivalence (or all rows if fewer).
            X_samp = X_ref.iloc[: min(100, len(X_ref))].to_numpy(dtype=np.float32)
            eq = equivalence_check(est, Path(res["path"]), X_samp)
            bench = latency_bench(Path(res["path"]), X_samp)
            _edge_artifacts[(family, "feature_level", int(w))] = Path(res["path"])

        _edge_rows.append({
            "family":          family,
            "strategy":        "feature_level",
            "window":          int(w),
            "status":          res["status"],
            "size_kb":         round(res["bytes"] / 1024.0, 2) if res["bytes"] else 0.0,
            "latency_ms_mean": bench.get("mean_ms", float("nan")),
            "latency_ms_p95":  bench.get("p95_ms", float("nan")),
            "max_abs_diff":    eq.get("max_abs_diff", float("nan")),
            "reason":          res.get("reason") or eq.get("reason", ""),
        })
        _equivalence_log[model_key] = {"export": res, "equivalence": eq, "latency": bench}
    print(f"edge export: {sum(1 for r in _edge_rows if r['status'] == 'ok')} of "
          f"{len(_edge_rows)} models exported successfully")
'''


# ──────────────────────── 23. code-assemble-report ─────────────────────
CODE_ASSEMBLE_REPORT = '''_fig_dashboard = None
_fig_confusion = None
_fig_per_class_f1 = None
_fig_size_latency = None

if M8A_SKIPPED:
    print("(code-assemble-report skipped.)")
else:
    # Dashboard data rows.
    dash_rows = [{
        "family":   r["family"],
        "strategy": r["strategy"],
        "window":   r["window"],
        "val_macro_f1":  r["val_macro_f1"],
        "test_macro_f1": r["test_macro_f1"],
    } for r in _metrics_rows]
    _fig_dashboard = fig_dashboard(dash_rows)

    # Pick best FLF model for confusion + per-class F1.
    flf_rows = [r for r in _metrics_rows if r["strategy"] == "feature_level"]
    best = max(flf_rows, key=lambda r: r.get("val_macro_f1", float("-inf"))) if flf_rows else None
    if best is not None and "val_metrics" in best and best["val_metrics"].get("confusion_matrix"):
        cm_df = pd.DataFrame(best["val_metrics"]["confusion_matrix"])
        _fig_confusion = fig_confusion(cm_df,
                                       title=f"Confusion: {best['family']} / FLF / {best['window']}s (val)")
        pc_rows = []
        for cls, d in best["val_metrics"].get("per_class", {}).items():
            pc_rows.append({"class": cls, "f1": d.get("f1", {}).get("machine", float("nan"))})
        _fig_per_class_f1 = fig_per_class_f1(pc_rows)
    else:
        _fig_confusion = fig_confusion(pd.DataFrame())
        _fig_per_class_f1 = fig_per_class_f1([])

    edge_df = pd.DataFrame(_edge_rows)
    _fig_size_latency = fig_size_latency(edge_df[edge_df["status"] == "ok"] if not edge_df.empty else edge_df)
'''


# ──────────────────────────── 24. code-finalise ────────────────────────
CODE_FINALISE = '''def run_m8a(run_folder: Path, fe_ids_by_user: dict[str, str],
            metrics_rows: list[dict],
            flf_models: dict, flf_hpo: dict, flf_hpo_info: dict,
            dlf_models: dict, dlf_combiner: dict,
            per_mod_models: dict, edge_rows: list[dict],
            equivalence_log: dict, edge_artifacts: dict,
            fig_html: dict, cfg: dict) -> dict:
    import joblib
    t0 = datetime.now(timezone.utc)
    models_root = run_folder / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    m8a_id = _auto_m8a_id(models_root)
    out_dir = models_root / m8a_id

    # 1. Per-family classifiers.
    for (family, w), est in flf_models.items():
        sub = out_dir / "classifiers" / "feature_level" / family / f"{w}s"
        sub.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(est, sub / "model.joblib")
        except Exception as ex:
            warnings.warn(f"joblib dump failed for {family} {w}s: {ex!r}", UserWarning)
        # Find metrics row.
        row = next((r for r in metrics_rows
                     if r["family"] == family and r["window"] == w
                     and r["strategy"] == "feature_level"), None)
        if row:
            metrics_payload = {
                "family":   family, "window":   int(w), "strategy": "feature_level",
                "val":  row["val_metrics"], "test": row["test_metrics"],
            }
            # ClusterThenLabel wrappers (KMeans/GMM): record the
            # cluster -> label probability matrix for audit.
            try:
                last = est.steps[-1][1] if hasattr(est, "steps") else est
                if hasattr(last, "_cluster_label_probs") and hasattr(last, "classes_"):
                    metrics_payload["cluster_to_label_map"] = {
                        "classes": [str(c) for c in last.classes_.tolist()],
                        "cluster_label_probs": last._cluster_label_probs.tolist(),
                    }
            except Exception:
                pass
            _atomic_write_json(sub / "metrics.json", metrics_payload)
        hpo_df = flf_hpo.get((family, int(w)), pd.DataFrame())
        _atomic_write_df(sub / "hpo_results.csv", hpo_df if not hpo_df.empty else pd.DataFrame([{"note": "hpo_skipped"}]))

    # 2. DLF per-family.
    for (family, w), per_mod in dlf_models.items():
        sub = out_dir / "classifiers" / "decision_level" / family / f"{w}s"
        (sub / "per_modality").mkdir(parents=True, exist_ok=True)
        for mod, est in per_mod.items():
            try:
                joblib.dump(est, sub / "per_modality" / f"{mod}.joblib")
            except Exception as ex:
                warnings.warn(f"joblib dump failed DLF {family}/{mod}: {ex!r}", UserWarning)
        combiner = dlf_combiner.get((family, int(w)))
        if combiner is not None:
            try:
                joblib.dump(combiner, sub / "combiner.joblib")
            except Exception as ex:
                warnings.warn(f"combiner dump failed {family} {w}s: {ex!r}", UserWarning)
        row = next((r for r in metrics_rows
                     if r["family"] == family and r["window"] == w
                     and r["strategy"] == "decision_level"), None)
        if row:
            _atomic_write_json(sub / "metrics.json", {
                "family": family, "window": int(w), "strategy": "decision_level",
                "combiner": cfg["dlf_combiner"],
                "val": row["val_metrics"], "test": row["test_metrics"],
                "modalities": row.get("modalities", []),
            })

    # 3. Per-modality baselines.
    for (family, w, mod), est in per_mod_models.items():
        sub = out_dir / "classifiers" / "per_modality_baseline" / family / f"{w}s" / mod
        sub.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(est, sub / "model.joblib")
        except Exception as ex:
            warnings.warn(f"joblib dump failed baseline {family}/{mod}: {ex!r}", UserWarning)
        row = next((r for r in metrics_rows
                     if r["family"] == family and r["window"] == w
                     and r["strategy"] == f"per_modality/{mod}"), None)
        if row:
            _atomic_write_json(sub / "metrics.json", {
                "family": family, "window": int(w), "modality": mod,
                "strategy": "per_modality",
                "val": row["val_metrics"], "test": row["test_metrics"],
            })

    # 4. Edge exports.
    edge_dir = out_dir / "edge_exports"
    edge_dir.mkdir(parents=True, exist_ok=True)
    for (family, strategy, w), tmp_path in edge_artifacts.items():
        final = edge_dir / f"{family}_{strategy}_{w}s.onnx"
        try:
            if tmp_path.exists():
                _atomic_write_bytes(final, tmp_path.read_bytes())
        except Exception as ex:
            warnings.warn(f"edge_export move failed {family}: {ex!r}", UserWarning)
    _atomic_write_df(edge_dir / "size_latency.csv", pd.DataFrame(edge_rows))
    _atomic_write_json(edge_dir / "equivalence.json", equivalence_log)
    # Remove the cwd-relative staging dir created by code-edge-export so it
    # doesn't litter the working directory across runs.
    shutil.rmtree(Path("_M8A_TMP_"), ignore_errors=True)

    # 5. qc.json
    qc = {
        "smote":              cfg["smote"],
        "class_balance":      cfg.get("class_balance",
                                       {"train": {}, "val": {}, "test": {}}),
        "n_train":            cfg.get("n_train", 0),
        "n_val":              cfg.get("n_val", 0),
        "n_test":             cfg.get("n_test", 0),
        "n_flf_models":       len(flf_models),
        "n_dlf_models":       len(dlf_models),
        "n_per_mod_models":   len(per_mod_models),
        "n_edge_exports_ok":  int(sum(1 for r in edge_rows if r["status"] == "ok")),
        "hpo_skipped_count":  int(sum(1 for info in flf_hpo_info.values() if info.get("hpo_skipped"))),
    }
    _atomic_write_json(out_dir / "qc.json", qc)

    # 6. figures + report
    for name, html_str in fig_html.items():
        if html_str is not None:
            (out_dir / "figures").mkdir(parents=True, exist_ok=True)
            _atomic_write_text(out_dir / "figures" / f"{name}.html",
                               f"<!doctype html><html><body>{html_str}</body></html>")

    report_html = render_m8a_report(
        run_id=run_folder.name, model_id=m8a_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        elapsed_s=(datetime.now(timezone.utc) - t0).total_seconds(),
        families=cfg["families"], strategies=cfg["strategies"],
        windows=cfg["windows"],
        n_train=cfg["n_train"], n_val=cfg["n_val"], n_test=cfg["n_test"],
        smote=cfg["smote"], metrics_rows=metrics_rows,
        fig_dashboard_html=fig_html.get("dashboard", ""),
        fig_confusion_html=fig_html.get("confusion", ""),
        fig_per_class_f1_html=fig_html.get("per_class_f1", ""),
        fig_size_latency_html=fig_html.get("size_latency", ""),
    )
    _atomic_write_text(out_dir / "comparison_report.html", report_html)

    # 7. manifest.json (last -- signals success).
    manifest = {
        "source_tag":           M8A_SOURCE_TAG,
        "model_id":             m8a_id,
        "source_run":           run_folder.name,
        "source_fe_ids":        fe_ids_by_user,
        "created_at":           datetime.now(timezone.utc).isoformat(),
        "seed":                 int(cfg["seed"]),
        "families":             cfg["families"],
        "strategies":           cfg["strategies"],
        "windows":              cfg["windows"],
        "dlf_combiner":         cfg["dlf_combiner"],
        "n_iter_hpo":           int(cfg["n_iter_hpo"]),
        "cv_folds":             int(cfg["cv_folds"]),
        "quantize":             bool(cfg["quantize"]),
        "smote":                cfg["smote"],
        "n_train":              cfg["n_train"],
        "n_val":                cfg["n_val"],
        "n_test":               cfg["n_test"],
        "edge_export_format":   "onnx",
        "packages":             _packages_snapshot(),
        "elapsed_s":            (datetime.now(timezone.utc) - t0).total_seconds(),
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


_m8a_save_report: dict | None = None


def _do_save_m8a(_=None):
    global _m8a_save_report
    if M8A_SKIPPED:
        print("(skipped)")
        return
    # Compute partition sizes from the chosen windows.
    n_train = n_val = n_test = 0
    class_balance: dict[str, dict[str, int]] = {"train": {}, "val": {}, "test": {}}
    for w, df in features_by_window.items():
        if df.empty:
            continue
        n_train += int((df["partition"] == "train").sum())
        n_val   += int((df["partition"] == "val").sum())
        n_test  += int((df["partition"] == "test").sum())
        for part in ("train", "val", "test"):
            sub_lab = df.loc[df["partition"] == part, "target_label"]
            for lab, cnt in sub_lab.value_counts().items():
                class_balance[part][str(lab)] = (
                    class_balance[part].get(str(lab), 0) + int(cnt)
                )
    cfg = {
        "seed": int(M8A_SEED),
        "families":   list(M8A_FAMILIES),
        "strategies": list(M8A_STRATEGIES),
        "windows":    list(int(w) for w in M8A_WINDOWS),
        "dlf_combiner": str(M8A_DLF_COMBINER),
        "n_iter_hpo": int(M8A_N_ITER_HPO),
        "cv_folds":   int(M8A_CV_FOLDS),
        "quantize":   bool(M8A_QUANTIZE),
        "smote":      {**dict(M8A_SMOTE),
                        "per_fold_stats": list(_smote_stats_log.values())},
        "n_train":    n_train, "n_val": n_val, "n_test": n_test,
        "class_balance": class_balance,
    }
    fig_html = {
        "dashboard":    fig_to_div(_fig_dashboard)    if _fig_dashboard    else "",
        "confusion":    fig_to_div(_fig_confusion)    if _fig_confusion    else "",
        "per_class_f1": fig_to_div(_fig_per_class_f1) if _fig_per_class_f1 else "",
        "size_latency": fig_to_div(_fig_size_latency) if _fig_size_latency else "",
    }
    _m8a_save_report = run_m8a(
        run_folder=run_folder, fe_ids_by_user=fe_ids_by_user,
        metrics_rows=_metrics_rows,
        flf_models=_flf_models, flf_hpo=_flf_hpo, flf_hpo_info=_flf_hpo_info,
        dlf_models=_dlf_models, dlf_combiner=_dlf_combiner,
        per_mod_models=_per_mod_models, edge_rows=_edge_rows,
        equivalence_log=_equivalence_log, edge_artifacts=_edge_artifacts,
        fig_html=fig_html, cfg=cfg,
    )
    print(f"wrote models/{_m8a_save_report['model_id']}  "
          f"(families={len(_m8a_save_report['families'])}  "
          f"strategies={len(_m8a_save_report['strategies'])})")


import sys
if not M8A_SKIPPED:
    if sys.stdout.isatty() or globals().get("M8A_MODE") == "skip":
        save_btn = widgets.Button(description="Save M8a models", button_style="primary",
                                   icon="floppy-o")
        save_out = widgets.Output()

        def _on_save(_):
            with save_out:
                clear_output()
                _do_save_m8a()

        save_btn.on_click(_on_save)
        display(save_btn, save_out)
    else:
        _do_save_m8a()
        print("headless fallback: M8a auto-saved.")
'''


# ─────────────────────────── 25. code-verify ───────────────────────────
CODE_VERIFY = '''if M8A_SKIPPED or _m8a_save_report is None:
    print("(code-verify skipped - M8a not running.)")
else:
    m8a_id = _m8a_save_report["model_id"]
    out_dir = run_folder / "models" / m8a_id
    # Manifest.
    man = json.loads((out_dir / "manifest.json").read_text())
    assert man["source_tag"] == M8A_SOURCE_TAG, man
    assert man["source_run"] == run_folder.name, man

    # At least one classifier wrote a metrics.json somewhere.
    any_metrics = list((out_dir / "classifiers").rglob("metrics.json"))
    assert any_metrics, f"no metrics.json under {out_dir/'classifiers'}"

    # Report size sanity.
    rpt = out_dir / "comparison_report.html"
    assert rpt.exists(), rpt
    assert rpt.stat().st_size > 2000, f"report too small ({rpt.stat().st_size} B)"

    # Edge exports folder exists + size_latency table written.
    assert (out_dir / "edge_exports" / "size_latency.csv").exists()
    assert (out_dir / "edge_exports" / "equivalence.json").exists()

    # qc.json.
    qc = json.loads((out_dir / "qc.json").read_text())
    assert "smote" in qc, qc

    print(f"ALL M8A DISK CHECKS PASSED ({len(any_metrics)} metrics.json written)")
'''


# ──────────────────────────── Build the notebook ───────────────────────
def build() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(MD_INTRO,                 id="md-intro"),
        new_code_cell(CODE_SETUP,                   id="code-setup"),
        new_markdown_cell(MD_DESIGN,                id="md-design"),
        new_code_cell(CODE_HELPERS_IO,              id="code-helpers-io"),
        new_code_cell(CODE_HELPERS_DATA,            id="code-helpers-data"),
        new_code_cell(CODE_HELPERS_SMOTE,           id="code-helpers-smote"),
        new_code_cell(CODE_HELPERS_DEVICE,          id="code-helpers-device"),
        new_code_cell(CODE_HELPERS_PIPELINE,        id="code-helpers-pipeline"),
        new_code_cell(CODE_HELPERS_UNSUPERVISED,    id="code-helpers-unsupervised"),
        new_code_cell(CODE_HELPERS_HPO,             id="code-helpers-hpo"),
        new_code_cell(CODE_HELPERS_FUSION,          id="code-helpers-fusion"),
        new_code_cell(CODE_HELPERS_METRICS,         id="code-helpers-metrics"),
        new_code_cell(CODE_HELPERS_EXPORT,          id="code-helpers-export"),
        new_code_cell(CODE_HELPERS_VIZ,             id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_REPORT,          id="code-helpers-report"),
        new_markdown_cell(MD_MENU,                  id="md-menu"),
        new_code_cell(CODE_MENU,                    id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,           id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,                    id="code-load"),
        new_code_cell(CODE_ELIGIBILITY,             id="code-eligibility"),
        new_code_cell(CODE_TRAIN_FLF,               id="code-train-flf"),
        new_code_cell(CODE_TRAIN_DLF,               id="code-train-dlf"),
        new_code_cell(CODE_TRAIN_PER_MOD,           id="code-train-per-modality"),
        new_code_cell(CODE_EDGE_EXPORT,             id="code-edge-export"),
        new_code_cell(CODE_ASSEMBLE_REPORT,         id="code-assemble-report"),
        new_code_cell(CODE_FINALISE,                id="code-finalise"),
        new_code_cell(CODE_VERIFY,                  id="code-verify"),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"wrote {NB_PATH}  ({len(nb.cells)} cells)")


if __name__ == "__main__":
    build()
