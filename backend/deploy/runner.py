"""Deploy runner — load best model, predict on a folder of fresh users.

Pipeline per user:
  raw 6 CSVs -> M6 preprocess_*  ->  combined.csv (resampled 64 Hz)
            -> M7 sliding window -> compute_features_window
            -> M9 safe_predict_proba (M8a)  + M9 infer_seq (M8b, optional)
            -> M9b confidence_metrics + apply_calibrator
            -> predictions.csv per user

Output layout:
  <output_dir>/
    manifest.json                  # source_tag, m9b_id, model_id, host, ...
    <user_id>/predictions.csv      # one row per window
    <user_id>/qc.json              # M6 qc-per-signal counts

Auto-resolves the most-recent RUN-*/confidence/M9B-* unless RUN_ID / M9B_ID
are supplied. Designed to work with the same user-folder shape M2 produces.
"""
from __future__ import annotations

import socket
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.core.helpers import (
    atomic_write_df, atomic_write_json, packages_snapshot,
)
from backend.core.paths import RUNS_ROOT, resolve_latest_run, resolve_latest_subdir
from backend.core.device import pick_torch_device

from backend.ingest import from_fresh_csvs, from_run_id, RunBundle, UserRef
from backend.m6.run import (
    preprocess_eda, preprocess_bvp, preprocess_ibi,
    preprocess_st, preprocess_acc, preprocess_rr,
    SIGNAL_NAMES,
)
from backend.m7.run import compute_features_window, FeatureConfig
from backend.deploy.loaders import (
    EMOTION_LABELS, safe_predict_proba,
    load_m8a_classifier, load_m8b_sequence_model,
    load_best_models, load_fitted_calibrator,
    apply_calibrator, confidence_metrics,
)


SOURCE_TAG = "deploy_v1"


# ─── path resolution ─────────────────────────────────────────────────


def _resolve_train_run(train_run_id: str | None) -> Path:
    """Where do M8a/M8b/M9/M9b artefacts live? Default = latest RUN-* under RUNS_ROOT."""
    if train_run_id:
        p = RUNS_ROOT / train_run_id
        if not p.exists():
            raise FileNotFoundError(f"train_run_id not found: {p}")
        return p
    p = resolve_latest_run()
    if p is None:
        raise FileNotFoundError(f"No RUN-* found under {RUNS_ROOT}")
    return p


def _resolve_m9b(train_run: Path, m9b_id: str | None) -> Path:
    if m9b_id:
        p = train_run / "confidence" / m9b_id
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    name = resolve_latest_subdir(train_run / "confidence", "M9B")
    if name is None:
        raise FileNotFoundError(f"No M9B-* under {train_run}/confidence/")
    return train_run / "confidence" / name


def _resolve_m8a(train_run: Path, m8a_id: str | None) -> Path:
    if m8a_id:
        p = train_run / "models" / m8a_id
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    name = resolve_latest_subdir(train_run / "models", "M8A")
    if name is None:
        raise FileNotFoundError(f"No M8A-* under {train_run}/models/")
    return train_run / "models" / name


def _resolve_m8b(train_run: Path, m8b_id: str | None) -> Path | None:
    if m8b_id:
        p = train_run / "models" / m8b_id
        return p if p.exists() else None
    name = resolve_latest_subdir(train_run / "models", "M8B")
    if name is None:
        return None
    return train_run / "models" / name


# ─── per-user data load + preprocess ──────────────────────────────────


def _load_raw_user(user_dir: Path | UserRef) -> dict[str, pd.DataFrame]:
    """Load 6 raw signal CSVs. Accepts either a Path or a UserRef.

    Using UserRef means the caller can come from any ingester (synthetic /
    on-disk run / fresh CSVs); the dict-of-DataFrames shape is identical.
    """
    raw: dict[str, pd.DataFrame] = {}
    base = user_dir.raw_csv_dir if isinstance(user_dir, UserRef) else user_dir
    for sig in SIGNAL_NAMES:
        p = base / f"{sig}.csv"
        raw[sig] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return raw


def _preprocess_user(raw: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], dict[str, dict]]:
    """Run M6 per-signal cleaners. Returns (cleaned_per_signal, qc_per_signal)."""
    cleaned: dict[str, pd.DataFrame] = {}
    qc: dict[str, dict] = {}
    for sig, df in raw.items():
        if df.empty:
            cleaned[sig] = df
            qc[sig] = {"signal": sig, "n_in": 0, "skipped": True}
            continue
        try:
            if sig == "EDA":
                c, q = preprocess_eda(df)
            elif sig == "BVP":
                c, q = preprocess_bvp(df, raw.get("ACC"))
            elif sig == "IBI":
                c, q = preprocess_ibi(df)
            elif sig == "ST":
                c, q = preprocess_st(df)
            elif sig == "ACC":
                c, q = preprocess_acc(df)
            elif sig == "RR":
                c, q = preprocess_rr(df)
            else:
                continue
            cleaned[sig] = c
            qc[sig] = q
        except Exception as ex:
            warnings.warn(f"preprocess {sig} failed: {ex!r}", UserWarning)
            cleaned[sig] = df
            qc[sig] = {"signal": sig, "error": repr(ex)}
    return cleaned, qc


# ─── windowing + per-window feature extraction ────────────────────────


def _slice_window(per_sig: dict[str, pd.DataFrame], t0: float, t1: float
                   ) -> dict[str, pd.DataFrame]:
    """Build a window_data dict for M7's compute_features_window."""
    out: dict[str, pd.DataFrame] = {}
    for sig, df in per_sig.items():
        if df.empty or "timestamp_s" not in df.columns:
            out[sig] = pd.DataFrame()
            continue
        mask = (df["timestamp_s"] >= t0) & (df["timestamp_s"] < t1)
        out[sig] = df.loc[mask].reset_index(drop=True)
    out["combined"] = pd.DataFrame()  # cross-signal correlations skipped here
    return out


def _build_feature_matrix(cleaned: dict[str, pd.DataFrame], window_s: float,
                          stride_s: float) -> pd.DataFrame:
    """Slide windows across cleaned signals; emit one row per window."""
    cfg = FeatureConfig(window_s=float(window_s), stride_s=float(stride_s))

    # Determine the user's t-range from any non-empty signal.
    t_min, t_max = None, None
    for df in cleaned.values():
        if not df.empty and "timestamp_s" in df.columns:
            ts = df["timestamp_s"]
            t_min = ts.min() if t_min is None else min(t_min, ts.min())
            t_max = ts.max() if t_max is None else max(t_max, ts.max())
    if t_min is None or t_max is None:
        return pd.DataFrame()

    rows: list[dict] = []
    t = float(t_min)
    while t + window_s <= float(t_max):
        wd = _slice_window(cleaned, t, t + window_s)
        feats = compute_features_window(wd, cfg)
        feats["t_start"] = t
        feats["t_end"] = t + window_s
        rows.append(feats)
        t += stride_s
    return pd.DataFrame(rows)


# ─── per-user inference ───────────────────────────────────────────────


def _predict_user(features_df: pd.DataFrame, classifier: Any,
                  calibrator: Any | None) -> pd.DataFrame:
    """Run the classifier on one user's feature matrix; return a tidy predictions DataFrame."""
    if features_df.empty:
        return pd.DataFrame()

    # Align feature columns to what the trained pipeline expects.
    expected = getattr(classifier, "feature_names_in_", None)
    if expected is not None:
        expected = list(expected)
        # NaN-fill any missing columns; drop extras.
        missing = [c for c in expected if c not in features_df.columns]
        for c in missing:
            features_df[c] = np.nan
        X = features_df[expected].copy()
    else:
        # No schema stored — drop our metadata cols and pass the rest.
        meta = {"t_start", "t_end"}
        X = features_df[[c for c in features_df.columns if c not in meta]].copy()

    X = X.apply(pd.to_numeric, errors="coerce").astype(float).fillna(0.0)
    y_pred, proba, classes_ = safe_predict_proba(classifier, X, EMOTION_LABELS)
    top1, margin, entropy = confidence_metrics(proba)
    if calibrator is not None:
        top1_cal = apply_calibrator(calibrator, top1)
    else:
        top1_cal = top1

    out = pd.DataFrame({
        "t_start":          features_df["t_start"].values,
        "t_end":            features_df["t_end"].values,
        "predicted_label":  y_pred,
        "top1_proba":       top1,
        "top1_proba_calibrated": top1_cal,
        "margin":           margin,
        "entropy":          entropy,
    })
    # Per-class probabilities, aligned to the model's classes_ order.
    for j, c in enumerate(classes_):
        out[f"p_{c}"] = proba[:, j]
    return out


# ─── main entry point ─────────────────────────────────────────────────


def deploy_predict(
    *,
    input_dir: Path,
    output_dir: Path,
    m9b_id: str | None = None,
    m8a_id: str | None = None,
    m8b_id: str | None = None,
    train_run_id: str | None = None,
    window_s: int = 15,
    stride_s: float = 5.0,
    use_calibrator: bool = True,
    use_sequence: bool = False,
) -> dict:
    """Run the deploy pipeline. See module docstring for full contract.

    Returns the deploy manifest dict (also written to output_dir/manifest.json).
    """
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_run = _resolve_train_run(train_run_id)
    m9b_root = _resolve_m9b(train_run, m9b_id)
    m8a_root = _resolve_m8a(train_run, m8a_id)
    m8b_root = _resolve_m8b(train_run, m8b_id) if use_sequence else None

    # Best-model selection.
    best = load_best_models(m9b_root)
    if window_s not in best:
        raise ValueError(f"No best_models entry for window={window_s}s. "
                         f"Available: {sorted(best.keys())}")
    if "classifier" not in best[window_s] or not best[window_s]["classifier"]:
        raise ValueError(f"No rank-1 classifier in best_models for {window_s}s")
    top_clf = best[window_s]["classifier"][0]
    print(f"[deploy] m9b           : {m9b_root.name}")
    print(f"[deploy] best clf      : {top_clf['model_id']}")
    print(f"[deploy] window_s      : {window_s}")
    print(f"[deploy] stride_s      : {stride_s}")

    # Load the classifier.
    classifier = load_m8a_classifier(
        m8a_root,
        family=top_clf["family"],
        strategy=top_clf["strategy"],
        window_s=int(top_clf["window"]),
        modality=top_clf.get("modality"),
    )

    # Load calibrator (None if not present).
    calibrator = None
    if use_calibrator:
        calibrator = load_fitted_calibrator(m9b_root, top_clf["model_id"])
    print(f"[deploy] calibrator    : {'loaded' if calibrator is not None else 'none'}")

    # Use the unified ingester to wrap input_dir as a label-less RunBundle.
    bundle: RunBundle = from_fresh_csvs(input_dir)
    print(f"[deploy] users         : {bundle.n_users} (source={bundle.source})")

    # Per-user inference.
    per_user_summary: list[dict] = []
    n_total_windows = 0
    for uref in bundle.iter_users():
        uid = uref.user_id
        t_user_start = time.perf_counter()
        raw = _load_raw_user(uref)
        if all(df.empty for df in raw.values()):
            print(f"[deploy] {uid}: no signals found, skipped")
            continue

        cleaned, qc = _preprocess_user(raw)
        feats = _build_feature_matrix(cleaned, window_s=window_s, stride_s=stride_s)
        if feats.empty:
            print(f"[deploy] {uid}: no full windows, skipped")
            continue

        preds = _predict_user(feats, classifier, calibrator)
        if preds.empty:
            print(f"[deploy] {uid}: prediction returned empty")
            continue

        out_user_dir = output_dir / uid
        out_user_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_df(out_user_dir / "predictions.csv", preds)
        atomic_write_json(out_user_dir / "qc.json", qc)
        elapsed = time.perf_counter() - t_user_start
        per_user_summary.append({
            "user_id": uid,
            "n_windows": int(len(preds)),
            "elapsed_s": round(elapsed, 3),
            "predicted_classes": preds["predicted_label"].nunique(),
        })
        n_total_windows += len(preds)
        print(f"[deploy] {uid}: {len(preds)} windows in {elapsed:.1f}s -> {out_user_dir / 'predictions.csv'}")

    # Manifest.
    total_elapsed = time.perf_counter() - started
    manifest = {
        "source_tag": SOURCE_TAG,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": total_elapsed,
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "train_run_id": train_run.name,
        "m9b_id": m9b_root.name,
        "m8a_id": m8a_root.name,
        "m8b_id": m8b_root.name if m8b_root else None,
        "best_classifier": top_clf,
        "use_calibrator": use_calibrator and calibrator is not None,
        "window_s": window_s,
        "stride_s": stride_s,
        "n_users_processed": len(per_user_summary),
        "n_total_windows": n_total_windows,
        "per_user_summary": per_user_summary,
        "host": socket.gethostname(),
        "torch_device": str(pick_torch_device()),
        "packages": packages_snapshot(),
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    print(f"[deploy] done — {len(per_user_summary)} users, "
          f"{n_total_windows} windows in {total_elapsed:.1f}s")
    print(f"[deploy] manifest      : {output_dir / 'manifest.json'}")
    return manifest
