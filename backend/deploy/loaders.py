"""Deploy-specific model loading + confidence helpers.

These helpers don't exist in the M9 / M9b notebook builders — they're
deploy-only abstractions that load a single specific (family, strategy,
window) tuple, rather than enumerating every artefact like M9 does.

Public API:
    load_m8a_classifier(m8a_root, family, strategy, window_s, modality)
    load_m8a_dlf_models(m8a_root, family, window_s) -> (per_mod, combiner)
    load_m8b_sequence_model(m8b_root, arch, window_s, device)
    load_best_models(m9b_root) -> {window: {kind: [...]}}
    load_fitted_calibrator(m9b_root, model_id) -> calibrator | None
    apply_calibrator(calibrator, top1) -> np.ndarray
    confidence_metrics(proba) -> (top1, margin, entropy)
    safe_predict_proba(pipe, X) -> (y_pred, y_proba, classes_)
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np

try:
    import torch
    import torch.nn as nn
    _HAS_TORCH = True
except Exception:
    torch = None      # type: ignore
    nn = None         # type: ignore
    _HAS_TORCH = False


EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                  "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]


# ─── classifier prediction (sklearn pipeline) ──────────────────────────


def safe_predict_proba(pipe: Any, X, classes: list[str] | None = None
                        ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Run pipe.predict + .predict_proba; return (y_pred, y_proba, classes_).

    Falls back to one-hot encoded predict if predict_proba unavailable.
    """
    classes = classes or EMOTION_LABELS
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


# ─── M8a single-classifier loaders ─────────────────────────────────────


def load_m8a_classifier(m8a_root: Path, family: str, strategy: str, window_s: int,
                        modality: str | None = None) -> Any:
    """Load a single M8a classifier joblib for (family, strategy, window)."""
    if strategy == "feature_level":
        p = m8a_root / "classifiers" / "feature_level" / family / f"{window_s}s" / "model.joblib"
    elif strategy == "decision_level":
        if modality is None:
            raise ValueError("decision_level requires modality= for the per-mod model "
                             "(or use load_m8a_dlf_models for the full bundle)")
        p = (m8a_root / "classifiers" / "decision_level" / family / f"{window_s}s"
             / "per_modality" / f"{modality}.joblib")
    elif strategy == "per_modality_baseline":
        if modality is None:
            raise ValueError("per_modality_baseline requires modality=")
        p = (m8a_root / "classifiers" / "per_modality_baseline" / family / f"{window_s}s"
             / modality / "model.joblib")
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")
    if not p.exists():
        raise FileNotFoundError(p)
    return joblib.load(p)


def load_m8a_dlf_models(m8a_root: Path, family: str, window_s: int
                         ) -> tuple[dict[str, Any], Any]:
    """Load all per-modality models + combiner for one DLF (family, window)."""
    base = m8a_root / "classifiers" / "decision_level" / family / f"{window_s}s"
    per_mod_dir = base / "per_modality"
    per_mod = {p.stem: joblib.load(p) for p in per_mod_dir.glob("*.joblib")}
    combiner_p = base / "combiner.joblib"
    combiner = joblib.load(combiner_p) if combiner_p.exists() else None
    return per_mod, combiner


# ─── M8b sequence model loader ─────────────────────────────────────────


def _instantiate_seq_arch(arch: str, n_features: int, hidden: int, n_layers: int,
                          dropout: float):
    """Reinstantiate the BiLSTM/GRU class with the saved hparams."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch unavailable — cannot load sequence models")
    rd = dropout if n_layers > 1 else 0.0

    class _RNN(nn.Module):
        def __init__(self, kind: str):
            super().__init__()
            if kind == "lstm":
                self.rnn = nn.LSTM(n_features, hidden, num_layers=n_layers,
                                   bidirectional=True, batch_first=True, dropout=rd)
            elif kind == "gru":
                self.rnn = nn.GRU(n_features, hidden, num_layers=n_layers,
                                  bidirectional=True, batch_first=True, dropout=rd)
            else:
                raise ValueError(f"unknown rnn kind: {kind}")
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * hidden, 64), nn.ReLU(),
                nn.Linear(64, len(EMOTION_LABELS)),
            )

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :])

    if arch == "BiLSTM":
        return _RNN("lstm")
    if arch == "GRU":
        return _RNN("gru")
    raise ValueError(f"unknown arch: {arch!r}")


def load_m8b_sequence_model(m8b_root: Path, arch: str, window_s: int,
                            device: Any | None = None) -> dict:
    """Load a single M8b sequence model checkpoint.

    Returns dict with: model (on device), scaler_mean, scaler_std,
    n_features, hparams, lookback_steps.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch unavailable — cannot load sequence models")
    p = m8b_root / "sequence_models" / arch / f"{window_s}s" / "best.pt"
    if not p.exists():
        raise FileNotFoundError(p)
    ckpt = joblib.load(p)
    hp = ckpt.get("hparams", {})
    n_features = int(ckpt.get("n_features", 0))
    model = _instantiate_seq_arch(
        arch=arch, n_features=n_features,
        hidden=int(hp.get("hidden", 64)),
        n_layers=int(hp.get("n_layers", 1)),
        dropout=float(hp.get("dropout", 0.2)),
    )
    sd = {k: torch.from_numpy(np.asarray(v))
          for k, v in ckpt.get("state_dict", {}).items()}
    model.load_state_dict(sd)
    if device is not None:
        model = model.to(device)
    model.eval()
    scaler_mean = np.asarray(ckpt.get("scaler_mean", []), dtype=np.float32)
    scaler_std = np.asarray(ckpt.get("scaler_std", []), dtype=np.float32)
    scaler_std = np.where(scaler_std == 0, 1.0, scaler_std).astype(np.float32)
    lookback_steps = int(180 // window_s)
    return {
        "model": model, "scaler_mean": scaler_mean, "scaler_std": scaler_std,
        "n_features": n_features, "hparams": hp,
        "lookback_steps": lookback_steps,
        "arch": arch, "window_s": window_s,
    }


# ─── M9b best-models reader + calibrator helpers ───────────────────────


def load_best_models(m9b_root: Path) -> dict[int, dict[str, list[dict]]]:
    """Read best_models.json. Returns dict keyed by window_s -> kind -> list."""
    p = m9b_root / "best_models.json"
    if not p.exists():
        raise FileNotFoundError(p)
    raw = json.loads(p.read_text())
    out: dict[int, dict[str, list[dict]]] = {}
    for w_key, by_kind in raw.items():
        try:
            w = int(w_key)
        except ValueError:
            continue
        out[w] = {kind: list(records) for kind, records in by_kind.items()}
    return out


def load_fitted_calibrator(m9b_root: Path, model_id: str) -> Any | None:
    """Load <model_id>.joblib from m9b_root/fitted_calibrators/, or None if missing."""
    p = m9b_root / "fitted_calibrators" / f"{model_id}.joblib"
    if not p.exists():
        return None
    try:
        return joblib.load(p)
    except Exception as ex:
        warnings.warn(f"Failed to load calibrator {p}: {ex!r}", UserWarning)
        return None


def apply_calibrator(calibrator: Any, top1: np.ndarray) -> np.ndarray:
    """Apply Platt or isotonic to a top-1 proba vector. Falls through on None."""
    if calibrator is None:
        return top1
    try:
        if hasattr(calibrator, "predict_proba"):
            return calibrator.predict_proba(top1.reshape(-1, 1))[:, 1]
        return np.asarray(calibrator.predict(top1))
    except Exception as ex:
        warnings.warn(f"Calibrator apply failed: {ex!r}", UserWarning)
        return top1


def confidence_metrics(proba: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row top-1, margin (top1 - top2), Shannon entropy."""
    if proba.size == 0:
        return (np.empty(0), np.empty(0), np.empty(0))
    top1 = proba.max(axis=1)
    sorted_p = np.sort(proba, axis=1)
    top2 = sorted_p[:, -2] if proba.shape[1] >= 2 else np.zeros(proba.shape[0])
    margin = top1 - top2
    p_safe = np.clip(proba, 1e-12, 1.0)
    entropy = -(p_safe * np.log(p_safe)).sum(axis=1)
    return top1, margin, entropy
