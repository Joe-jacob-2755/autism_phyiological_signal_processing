"""One-shot builder for 07_M7_features.ipynb.

Builds via nbformat (rather than NotebookEdit) because OneDrive + VS Code
can race on cell-level edits; nbformat writes the whole file in one rename.

Run:  py -3 backend/notebooks/_build_m7_notebook.py
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "07_M7_features.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 07 · M7 Feature Engineering — windowed feature vectors for classification + sequence prediction

**What M7 produces.** A per-user `features/FE-*/` overlay containing windowed feature vectors derived from M6's cleaned signals. Two output families:

- **Per-window feature tables** — `features_15s.parquet` and `features_30s.parquet` with ~110-130 features per row plus labels/partition. Drives M8's classification head.
- **Sequence tensors** — `sequence_3min/sequences_<W>s.npz` with 3-minute lookback windows and multi-label binary targets for "P(emotion in next 1 minute)". Drives M10's real-time prediction head.

**Read-only on M1-M6.** Writes only to `data/runs/<run_id>/user_XXX/features/FE-YYYYMMDD-HHMMSS-NNNN/`. Reads `preprocessed/` (M6) and optionally `splits/SPLIT-*/manifest.json` (M4) for the partition map.

**Live-readiness.** Every feature is computed by `compute_features_window(window_data, cfg)` — pure function of one window slice. M10 calls the same function with the trailing `window_s` of buffered live samples. PSD features that need >= 60 s emit NaN with a recorded reason (loud-fail same in training and live).

**Two fusion strategies.** `fusion/feature_level_<W>s.parquet` concatenates every signal's features into one vector. `fusion/decision_level_inputs_<W>s/<modality>.parquet` keeps per-signal blocks separate so M8 can train one model per modality and combine predictions.

**Explicit non-goals.**
- **No standardisation / z-scoring.** That happens per-fold in M8 to avoid leakage.
- **No model training.** M7 emits the data shape; M8 picks single-model vs per-modality architecture.
- **No live packet replay.** M10. M7's `compute_features_window` is the contract.

**Troubleshooting.** See [`ERROR_LOG.md`](ERROR_LOG.md)."""


# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import scipy.signal as _sig
import scipy.stats as _stats
from scipy.interpolate import CubicSpline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif

# Notebook-local paths (relative to backend/ which is the working dir when
# launching `jupyter` or `nbclient` from there).
RUNS_ROOT = Path("data/runs")

# Per-signal cleaned columns (mirrors M6 SIGNAL_COLUMN).
SIGNAL_NAMES = ["EDA", "BVP", "IBI", "ST", "ACC", "RR"]
SIGNAL_COLUMN = {
    "EDA": "EDA_uS", "BVP": "BVP_nT", "IBI": "IBI_ms",
    "ST":  "ST_degC", "RR":  "RR_brpm",
}
SIGNAL_RATE_HZ = {"EDA": 4, "BVP": 64, "IBI": 0, "ST": 4, "ACC": 32, "RR": 1}

# Window sizes (seconds) M7 always emits both; researchers can subset via menu.
WINDOW_CHOICES = [15, 30]
DEFAULT_STRIDE_S = 5.0

# Sequence task: 3-min lookback -> 1-min horizon, multi-label binary per emotion.
DEFAULT_LOOKBACK_S = 180.0
DEFAULT_HORIZON_S  = 60.0

# Feature-selection thresholds.
DEFAULT_VARIANCE_EPS = 1e-6
DEFAULT_CORR_THRESHOLD = 0.95
DEFAULT_TOP_K = 60                 # selected_features = union(top-K MI, top-K RF)
DEFAULT_RF_N_ESTIMATORS = 200

# PSD loud-fail threshold (HRV LF/HF and RR PSD only meaningful for >= 60 s).
PSD_MIN_WINDOW_S = 60.0

# Tag written into every features/FE-*/manifest.json.
M7_SOURCE_TAG = "m7_v1"

DEFAULT_SEED = 42
MIN_USERS_FOR_RUN = 1

# Lifted verbatim from M5 - same palette M2/M3/M4/M5/M6 use.
EMOTION_COLORS: dict[str, str] = {
    "Happy":    "#FFD23F", "Anger":    "#E63946", "Fear":     "#8338EC",
    "Sad":      "#457B9D", "Disgust":  "#6A994E", "Surprise": "#F4A261",
    "Hunger":   "#B5651D", "Thirst":   "#48CAE4", "Toilet":   "#A98467",
    "Tired":    "#9D8189", "SIB":      "#9D0208", "ATO":      "#D00000",
    "GAB":      "#F48C06",
}
EMOTION_CATEGORY = {
    "Happy": "affective", "Anger": "affective", "Fear": "affective",
    "Sad": "affective", "Disgust": "affective", "Surprise": "affective",
    "Hunger": "need", "Thirst": "need", "Toilet": "need", "Tired": "need",
    "SIB": "behavioural", "ATO": "behavioural", "GAB": "behavioural",
}
EMOTION_LABELS = list(EMOTION_COLORS.keys())   # 13-element ordered list

# Modality grouping for decision-level fusion (per the plan's SIGNAL_TO_MODALITY).
SIGNAL_TO_MODALITY = {
    "EDA": "EDA", "BVP": "BVP_IBI", "IBI": "BVP_IBI",
    "ST":  "ST",  "ACC": "ACC",     "RR":  "RR",
}
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## Per-signal feature menu + fusion / sequence shapes

All extractors are **pure functions of a single window slice** - no state, no future samples. Time-domain features are NaN-aware. Frequency-domain features emit NaN with a recorded `reason` when the window is too short (< 60 s for HRV PSD and RR PSD).

| Signal | First-degree (live-derivable) | Time-domain | Frequency-domain |
|--------|--------------------------------|-------------|------------------|
| EDA (4 Hz) | SCL (LP 0.05 Hz, optional cvxEDA), SCR (residual). SCR peak count, mean/sum amplitude, area-under-phasic, SCL slope | mean, std, min, max, range, median, IQR, MAD, skew, kurtosis | PSD power 0-0.05 Hz (tonic), 0.05-0.5 Hz (phasic), spectral entropy |
| BVP/IBI | HR = 60000/mean(IBI); RMSSD, SDNN, pNN50, mean/median/MAD IBI; BVP peak count + amplitude std | (covered above) | LF (0.04-0.15), HF (0.15-0.4), VLF (0.0033-0.04), LF/HF, total power. **NaN if window_s < 60 s.** |
| ST (4 Hz) | rate-of-change | mean, std, slope, min, max, range | low-band power 0-0.1 Hz |
| ACC (32 Hz) | per-axis mean/std, ACC_mag mean/std/RMS, SMA, zero-crossings on jerk | per-axis skew/kurtosis, activity index | spectral entropy, dominant freq, 0-3 Hz / 3-8 Hz band powers |
| RR (1 Hz)  | breath-rate variability | mean, std, slope, min, max, range | (skipped < 60 s; loud-fail like HRV) |

**Cross-signal:** Pearson `corr_HR_EDA`, `corr_HR_RR`, `corr_EDA_RR` per window.

**Quality:** `pct_modified_<SIG>` from M6's qc + `sqi_mean` / `sqi_min` from `combined.csv`.

### Sequence task (3-min lookback -> 1-min horizon)

Per anchor t_a:
- `X = features[t_a - 180s : t_a]` -> shape `(lookback_s/window_s, n_selected_features)` (12 for 15 s, 6 for 30 s)
- `y_now` = multi-label one-hot from `target_label` at t_a (shape (13,))
- `y_next1min` = multi-label binary; bit set iff that emotion appears in **any** window in `[t_a, t_a + 60s]`

Drop sequences with NaN-only lookback windows or session-boundary crossings."""


# ───────────────────── 4. code-helpers-features-eda ────────────────────
CODE_HELPERS_FEATURES_EDA = '''# EDA tonic/phasic decomposition + features.
# Default = LP/HP split (no extra dep). cvxEDA wired behind an opt-in path.

try:
    import cvxEDA as _cvxeda                          # noqa: F401
    _CVXEDA_AVAILABLE = True
except Exception:
    _CVXEDA_AVAILABLE = False


def _butter_lp(x: np.ndarray, fs: float, cutoff: float, order: int = 2) -> np.ndarray:
    """NaN-tolerant Butterworth low-pass via SOS + filtfilt. Falls back to a
    rolling-mean approximation when the input is too short for filtfilt."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    nan_mask = np.isnan(x)
    if nan_mask.all():
        return x.copy()
    if nan_mask.any():
        idx = np.arange(x.size)
        good = ~nan_mask
        x_in = np.interp(idx, idx[good], x[good])
    else:
        x_in = x.copy()
    nyq = fs / 2.0
    if cutoff >= nyq:
        return x_in
    try:
        sos = _sig.butter(order, cutoff / nyq, btype="lowpass", output="sos")
        pad = max(3 * (sos.shape[0] + 1), 10)
        if x_in.size <= pad:
            # Too short for filtfilt -> rolling mean of width = max(3, fs/cutoff)
            w = max(3, int(round(fs / max(cutoff, 1e-3))))
            if w >= x_in.size:
                return np.full_like(x_in, float(np.nanmean(x_in)))
            return pd.Series(x_in).rolling(w, min_periods=1, center=True).mean().to_numpy()
        return _sig.sosfiltfilt(sos, x_in)
    except Exception:
        return x_in


def decompose_eda(x: np.ndarray, fs: float, method: str = "lp_hp") -> tuple[np.ndarray, np.ndarray]:
    """Return (scl, scr).

    method="lp_hp": SCL = Butterworth LP at 0.05 Hz; SCR = x - SCL.
    method="cvxeda": calls cvxEDA if installed; falls back to lp_hp + UserWarning otherwise.
    """
    x = np.asarray(x, dtype=float)
    if method == "cvxeda" and _CVXEDA_AVAILABLE:
        try:
            r, p, t, l, d, e, obj = _cvxeda.cvxEDA(x, 1.0 / fs)  # type: ignore[attr-defined]
            return np.asarray(t, dtype=float), np.asarray(r, dtype=float)
        except Exception as ex:  # pragma: no cover - cvx specific
            warnings.warn(f"cvxEDA failed ({ex!r}); falling back to lp_hp.", UserWarning)
    elif method == "cvxeda" and not _CVXEDA_AVAILABLE:
        warnings.warn("cvxEDA not installed; falling back to lp_hp.", UserWarning)
    scl = _butter_lp(x, fs, cutoff=0.05, order=2)
    scr = x - scl
    return scl, scr


def scr_peaks(scr: np.ndarray, fs: float, *, min_amplitude_uS: float = 0.05,
              min_distance_s: float = 1.0) -> dict[str, float]:
    """Count + summarise SCR peaks. Returns dict with n, mean_amp, sum_amp, area."""
    out = {"n_peaks": 0.0, "mean_amp": 0.0, "sum_amp": 0.0, "area": 0.0}
    scr = np.asarray(scr, dtype=float)
    scr = scr[~np.isnan(scr)]
    if scr.size < 3:
        return out
    distance = max(1, int(round(min_distance_s * fs)))
    try:
        idx, props = _sig.find_peaks(scr, height=min_amplitude_uS, distance=distance)
    except Exception:
        return out
    if idx.size == 0:
        return out
    heights = props.get("peak_heights", scr[idx])
    out["n_peaks"] = float(idx.size)
    out["mean_amp"] = float(np.mean(heights))
    out["sum_amp"]  = float(np.sum(heights))
    # Trapezoidal AUC of the positive part of the phasic component.
    pos = np.clip(scr, 0, None)
    out["area"] = float(np.trapezoid(pos, dx=1.0 / max(fs, 1e-6)))
    return out


def scl_slope(scl: np.ndarray, fs: float) -> float:
    """Linear slope (uS / s) of SCL across the window via polyfit."""
    scl = np.asarray(scl, dtype=float)
    mask = ~np.isnan(scl)
    if mask.sum() < 2:
        return float("nan")
    t = np.arange(scl.size)[mask] / max(fs, 1e-6)
    try:
        m, _ = np.polyfit(t, scl[mask], 1)
    except Exception:
        return float("nan")
    return float(m)


def time_stats(x: np.ndarray) -> dict[str, float]:
    """Return mean/std/min/max/range/median/IQR/MAD/skew/kurtosis - NaN-tolerant."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    out = {k: float("nan") for k in ("mean", "std", "min", "max", "range",
                                       "median", "iqr", "mad", "skew", "kurtosis")}
    if x.size == 0:
        return out
    out["mean"] = float(np.mean(x))
    out["std"] = float(np.std(x, ddof=0))
    out["min"] = float(np.min(x))
    out["max"] = float(np.max(x))
    out["range"] = out["max"] - out["min"]
    out["median"] = float(np.median(x))
    q1, q3 = np.percentile(x, [25, 75])
    out["iqr"] = float(q3 - q1)
    out["mad"] = float(np.median(np.abs(x - out["median"])))
    if x.size > 2 and out["std"] > 0:
        out["skew"] = float(_stats.skew(x))
        out["kurtosis"] = float(_stats.kurtosis(x))
    else:
        out["skew"] = 0.0
        out["kurtosis"] = 0.0
    return out


def psd_band_power(x: np.ndarray, fs: float, bands: dict[str, tuple[float, float]],
                   nperseg: int | None = None) -> dict[str, float]:
    """Welch PSD; integrate power within each band. Returns NaN for any band
    that exceeds Nyquist or where the input is too short for Welch."""
    out = {f"power_{name}": float("nan") for name in bands}
    out["spectral_entropy"] = float("nan")
    x = np.asarray(x, dtype=float)
    mask = ~np.isnan(x)
    if mask.sum() < 8:
        return out
    x_in = x[mask]
    if nperseg is None:
        nperseg = min(256, max(8, x_in.size))
    try:
        f, p = _sig.welch(x_in, fs=fs, nperseg=nperseg)
    except Exception:
        return out
    if f.size == 0 or np.all(p == 0):
        return out
    nyq = fs / 2.0
    for name, (lo, hi) in bands.items():
        if lo >= nyq:
            continue
        hi_clip = min(hi, nyq)
        sel = (f >= lo) & (f <= hi_clip)
        if sel.any():
            out[f"power_{name}"] = float(np.trapezoid(p[sel], f[sel]))
    p_norm = p / max(float(np.sum(p)), 1e-12)
    p_norm = p_norm[p_norm > 0]
    out["spectral_entropy"] = float(-np.sum(p_norm * np.log(p_norm)))
    return out


# Inline self-tests - run at notebook execution time.
def _run_inline_eda_tests() -> None:
    fs = 4.0
    n = 60 * int(fs)  # 60 s window
    rng = np.random.default_rng(0)
    base = 5.0 + 0.001 * np.arange(n)            # slow rising tonic
    pulse = np.zeros(n)
    pulse[120] = 0.5; pulse[121] = 0.4; pulse[122] = 0.3   # one SCR pulse
    eda = base + pulse + 0.01 * rng.standard_normal(n)
    scl, scr = decompose_eda(eda, fs, method="lp_hp")
    assert scl.shape == eda.shape
    assert abs(np.mean(scl) - np.mean(eda)) < 0.2, "SCL should track tonic"
    peaks = scr_peaks(scr, fs)
    assert peaks["n_peaks"] >= 1, f"expected at least 1 SCR peak; got {peaks}"
    flat = np.full(n, 5.0)
    s = scl_slope(flat, fs)
    assert abs(s) < 1e-6, f"flat trace should have ~0 slope; got {s}"
    stats = time_stats(eda)
    assert all(k in stats for k in ("mean", "std", "iqr", "mad")), stats
    psd = psd_band_power(eda, fs, {"tonic": (0.0, 0.05), "phasic": (0.05, 0.5)})
    assert "power_tonic" in psd and "power_phasic" in psd, psd
    print("code-helpers-features-eda inline tests: OK")


_run_inline_eda_tests()
'''


# ────────────────────── 5. code-helpers-features-hr ────────────────────
CODE_HELPERS_FEATURES_HR = '''# Heart rate + HRV features from IBI (event-based) and BVP (64 Hz).

def hr_from_ibi(ibi_ms: np.ndarray) -> float:
    """Heart rate (bpm) = 60000 / mean(IBI_ms)."""
    ibi_ms = np.asarray(ibi_ms, dtype=float)
    ibi_ms = ibi_ms[~np.isnan(ibi_ms)]
    if ibi_ms.size == 0:
        return float("nan")
    return float(60000.0 / np.mean(ibi_ms))


def rmssd(ibi_ms: np.ndarray) -> float:
    """Root mean square of successive IBI differences (ms)."""
    ibi_ms = np.asarray(ibi_ms, dtype=float)
    ibi_ms = ibi_ms[~np.isnan(ibi_ms)]
    if ibi_ms.size < 2:
        return float("nan")
    d = np.diff(ibi_ms)
    return float(np.sqrt(np.mean(d * d)))


def sdnn(ibi_ms: np.ndarray) -> float:
    """Standard deviation of NN intervals (ms)."""
    ibi_ms = np.asarray(ibi_ms, dtype=float)
    ibi_ms = ibi_ms[~np.isnan(ibi_ms)]
    if ibi_ms.size < 2:
        return float("nan")
    return float(np.std(ibi_ms, ddof=1))


def pnn50(ibi_ms: np.ndarray) -> float:
    """Fraction of successive IBI differences > 50 ms."""
    ibi_ms = np.asarray(ibi_ms, dtype=float)
    ibi_ms = ibi_ms[~np.isnan(ibi_ms)]
    if ibi_ms.size < 2:
        return float("nan")
    d = np.abs(np.diff(ibi_ms))
    return float(np.mean(d > 50.0))


def welch_lf_hf(ibi_t_s: np.ndarray, ibi_ms: np.ndarray, *,
                window_s: float, fs_resample: float = 4.0) -> dict[str, float]:
    """LF / HF / VLF / LF_HF / total power via Welch on cubic-spline-resampled IBI.

    Loud-fail rule: returns NaN dict + reason when window_s < PSD_MIN_WINDOW_S
    (=60). M10 sees the same NaN behaviour in production.
    """
    out: dict[str, float] = {
        "lf_power": float("nan"), "hf_power": float("nan"),
        "vlf_power": float("nan"), "lf_hf_ratio": float("nan"),
        "total_power": float("nan"),
    }
    if window_s < PSD_MIN_WINDOW_S:
        out["psd_reason"] = "insufficient_data_for_psd"   # type: ignore[assignment]
        return out
    t = np.asarray(ibi_t_s, dtype=float)
    x = np.asarray(ibi_ms, dtype=float)
    mask = ~(np.isnan(t) | np.isnan(x))
    t, x = t[mask], x[mask]
    if t.size < 4:
        out["psd_reason"] = "too_few_beats"               # type: ignore[assignment]
        return out
    try:
        cs = CubicSpline(t, x, extrapolate=False)
    except Exception:
        out["psd_reason"] = "spline_failed"               # type: ignore[assignment]
        return out
    t_uniform = np.arange(t.min(), t.max(), 1.0 / fs_resample)
    if t_uniform.size < 8:
        out["psd_reason"] = "too_few_resampled_samples"   # type: ignore[assignment]
        return out
    x_uniform = cs(t_uniform)
    x_uniform = x_uniform[~np.isnan(x_uniform)]
    if x_uniform.size < 8:
        out["psd_reason"] = "spline_yielded_nan"          # type: ignore[assignment]
        return out
    nperseg = min(256, x_uniform.size)
    try:
        f, p = _sig.welch(x_uniform, fs=fs_resample, nperseg=nperseg)
    except Exception:
        out["psd_reason"] = "welch_failed"                # type: ignore[assignment]
        return out

    def _band(lo: float, hi: float) -> float:
        sel = (f >= lo) & (f <= hi)
        if not sel.any():
            return 0.0
        return float(np.trapezoid(p[sel], f[sel]))

    out["vlf_power"] = _band(0.0033, 0.04)
    out["lf_power"]  = _band(0.04, 0.15)
    out["hf_power"]  = _band(0.15, 0.40)
    out["total_power"] = out["vlf_power"] + out["lf_power"] + out["hf_power"]
    if out["hf_power"] > 0:
        out["lf_hf_ratio"] = out["lf_power"] / out["hf_power"]
    return out


def bvp_peak_features(bvp: np.ndarray, fs: float) -> dict[str, float]:
    """Count BVP peaks + std of their amplitudes."""
    out = {"bvp_peak_count": 0.0, "bvp_peak_amp_std": float("nan")}
    bvp = np.asarray(bvp, dtype=float)
    bvp = bvp[~np.isnan(bvp)]
    if bvp.size < 8:
        return out
    distance = max(1, int(round(0.4 * fs)))   # min 0.4 s between beats (= 150 bpm cap)
    try:
        idx, props = _sig.find_peaks(bvp, distance=distance)
    except Exception:
        return out
    out["bvp_peak_count"] = float(idx.size)
    if idx.size > 1:
        out["bvp_peak_amp_std"] = float(np.std(bvp[idx], ddof=1))
    return out


def _run_inline_hr_tests() -> None:
    # 60 bpm = 1000 ms IBI -> 30 beats in 30 s.
    ibi = np.full(30, 1000.0)
    assert abs(hr_from_ibi(ibi) - 60.0) < 1e-6
    assert rmssd(ibi) == 0.0
    assert sdnn(ibi) == 0.0
    assert pnn50(ibi) == 0.0

    # PSD loud-fail at < 60 s.
    out = welch_lf_hf(np.arange(0.0, 15.0, 0.5), np.full(30, 800.0), window_s=15.0)
    assert np.isnan(out["lf_power"]), out
    assert out.get("psd_reason") == "insufficient_data_for_psd", out

    # PSD with >= 60 s emits real numbers (synthetic 75 bpm with sinusoidal mod).
    t = np.cumsum(np.full(80, 0.8))   # ~64 s of 75 bpm beats
    x = 800.0 + 30.0 * np.sin(2 * np.pi * 0.1 * t)
    out = welch_lf_hf(t, x, window_s=80.0)
    assert not np.isnan(out["lf_power"]), out
    assert out["total_power"] > 0, out

    print("code-helpers-features-hr inline tests: OK")


_run_inline_hr_tests()
'''


# ──────────────────── 6. code-helpers-features-st-acc-rr ───────────────
CODE_HELPERS_FEATURES_ST_ACC_RR = '''# ST, ACC, RR feature extractors.

def st_features(st: np.ndarray, fs: float) -> dict[str, float]:
    """ST time-domain stats + slope + low-band PSD power."""
    out: dict[str, float] = {}
    stats = time_stats(st)
    out.update({f"st_{k}": v for k, v in stats.items()})
    out["st_slope"] = scl_slope(st, fs)         # linear slope deg/s
    out["st_d_mean"] = float(np.nanmean(np.diff(np.asarray(st, dtype=float)))) if st.size > 1 else float("nan")
    psd = psd_band_power(st, fs, {"low": (0.0, 0.1)})
    out["st_power_low"] = psd["power_low"]
    return out


def acc_features(acc_x: np.ndarray, acc_y: np.ndarray, acc_z: np.ndarray,
                 fs: float) -> dict[str, float]:
    """Per-axis stats + magnitude + SMA + activity index + PSD."""
    out: dict[str, float] = {}
    for name, axis in (("x", acc_x), ("y", acc_y), ("z", acc_z)):
        s = time_stats(axis)
        out[f"acc_{name}_mean"] = s["mean"]
        out[f"acc_{name}_std"]  = s["std"]
        out[f"acc_{name}_skew"] = s["skew"]
        out[f"acc_{name}_kurt"] = s["kurtosis"]
    arr = np.vstack([np.asarray(a, dtype=float) for a in (acc_x, acc_y, acc_z)])
    mask = ~np.isnan(arr).any(axis=0)
    if not mask.any():
        out["acc_mag_mean"] = out["acc_mag_std"] = out["acc_mag_rms"] = float("nan")
        out["acc_sma"] = out["acc_activity"] = out["acc_zc_jerk"] = float("nan")
        out["acc_spectral_entropy"] = out["acc_dom_freq"] = float("nan")
        out["acc_power_0_3hz"] = out["acc_power_3_8hz"] = float("nan")
        return out
    arr = arr[:, mask]
    mag = np.sqrt((arr * arr).sum(axis=0))
    out["acc_mag_mean"] = float(np.mean(mag))
    out["acc_mag_std"]  = float(np.std(mag, ddof=0))
    out["acc_mag_rms"]  = float(np.sqrt(np.mean(mag * mag)))
    out["acc_sma"] = float(np.mean(np.abs(arr).sum(axis=0)))
    out["acc_activity"] = float(np.sum((mag - np.mean(mag)) ** 2))
    if mag.size > 2:
        jerk = np.diff(mag) * fs
        signs = np.sign(jerk - np.mean(jerk))
        out["acc_zc_jerk"] = float(np.sum(signs[1:] != signs[:-1]))
    else:
        out["acc_zc_jerk"] = float("nan")
    psd = psd_band_power(mag, fs, {"0_3hz": (0.0, 3.0), "3_8hz": (3.0, 8.0)})
    out["acc_power_0_3hz"]      = psd["power_0_3hz"]
    out["acc_power_3_8hz"]      = psd["power_3_8hz"]
    out["acc_spectral_entropy"] = psd["spectral_entropy"]
    if mag.size >= 8:
        try:
            f, p = _sig.welch(mag, fs=fs, nperseg=min(256, mag.size))
            if f.size > 0 and np.any(p > 0):
                out["acc_dom_freq"] = float(f[int(np.argmax(p))])
            else:
                out["acc_dom_freq"] = float("nan")
        except Exception:
            out["acc_dom_freq"] = float("nan")
    else:
        out["acc_dom_freq"] = float("nan")
    return out


def rr_features(rr: np.ndarray, fs: float, window_s: float) -> dict[str, float]:
    """RR time-domain stats + slope + variability. PSD skipped (1 Hz, too few samples)."""
    out: dict[str, float] = {}
    stats = time_stats(rr)
    out.update({f"rr_{k}": v for k, v in stats.items()})
    out["rr_slope"] = scl_slope(rr, fs)
    arr = np.asarray(rr, dtype=float)
    arr = arr[~np.isnan(arr)]
    out["rr_brv"] = float(np.std(arr, ddof=1)) if arr.size >= 2 else float("nan")
    if window_s < PSD_MIN_WINDOW_S:
        out["rr_psd_reason"] = "insufficient_data_for_psd"   # type: ignore[assignment]
    return out


def _run_inline_st_acc_rr_tests() -> None:
    fs = 4.0
    st = 32.0 + 0.001 * np.arange(120)
    f = st_features(st, fs)
    assert "st_mean" in f and "st_slope" in f and "st_power_low" in f, f
    assert f["st_slope"] > 0, f
    fs_acc = 32.0
    n = fs_acc * 30
    t = np.arange(int(n)) / fs_acc
    ax = 0.1 * np.sin(2 * np.pi * 1.5 * t)
    ay = 0.0 * t
    az = 1.0 + 0.05 * np.cos(2 * np.pi * 1.5 * t)
    f = acc_features(ax, ay, az, fs_acc)
    assert "acc_mag_mean" in f and f["acc_mag_mean"] > 0, f
    assert "acc_dom_freq" in f and f["acc_dom_freq"] >= 0, f
    rr = np.array([16.0, 17.0, 16.5, 18.0, 17.0])
    f = rr_features(rr, 1.0, window_s=15.0)
    assert "rr_mean" in f and "rr_brv" in f, f
    assert f.get("rr_psd_reason") == "insufficient_data_for_psd", f
    print("code-helpers-features-st-acc-rr inline tests: OK")


_run_inline_st_acc_rr_tests()
'''


# ────────────────────── 7. code-helpers-features-cross ─────────────────
CODE_HELPERS_FEATURES_CROSS = '''# Cross-signal in-window correlations.

def cross_correlations(combined_window: pd.DataFrame, hr_value: float) -> dict[str, float]:
    """In-window Pearson r between proxies for HR (constant per window),
    EDA (rolling), and RR (rolling). Drops NaN pairs.

    Note: HR is a single scalar per window, so corr_HR_* uses HR repeated as a
    constant series - resulting Pearson r is undefined (zero variance). We
    instead use mean(BVP_nT) per ~1s sub-window as an HR proxy.
    """
    out = {"corr_HR_EDA": float("nan"), "corr_HR_RR": float("nan"),
           "corr_EDA_RR": float("nan")}
    if combined_window is None or combined_window.empty:
        return out
    df = combined_window
    n_subwin = 8
    if len(df) < n_subwin * 2:
        return out
    chunks = np.array_split(df, n_subwin)

    def _agg(col: str, agg: str = "mean") -> np.ndarray:
        if col not in df.columns:
            return np.array([])
        vals = []
        for ch in chunks:
            v = ch[col].to_numpy(dtype=float)
            v = v[~np.isnan(v)]
            if v.size == 0:
                vals.append(np.nan)
            elif agg == "mean":
                vals.append(float(np.mean(v)))
            else:
                vals.append(float(np.median(v)))
        return np.asarray(vals, dtype=float)

    bvp = _agg("BVP_nT")
    eda = _agg("EDA_uS")
    rr  = _agg("RR_brpm")

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        m = ~(np.isnan(a) | np.isnan(b))
        if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
            return float("nan")
        try:
            return float(np.corrcoef(a[m], b[m])[0, 1])
        except Exception:
            return float("nan")

    out["corr_HR_EDA"] = _safe_corr(bvp, eda)
    out["corr_HR_RR"]  = _safe_corr(bvp, rr)
    out["corr_EDA_RR"] = _safe_corr(eda, rr)
    _ = hr_value   # currently unused; reserved for future HR-trace fan-out
    return out
'''


# ─────────────────────── 8. code-helpers-windowing ─────────────────────
CODE_HELPERS_WINDOWING = '''# Sliding-window iterator + label-majority resolver. Pure functions.

def iter_windows(t_s: np.ndarray, window_s: float, stride_s: float) -> "list[tuple[float, float]]":
    """Yield (t_start, t_end) pairs covering the timeline. Last window
    truncated if it would extend past the end of the trace."""
    if t_s.size == 0:
        return []
    t0 = float(t_s[0])
    t_end = float(t_s[-1])
    out: list[tuple[float, float]] = []
    t = t0
    while t + window_s <= t_end + 1e-9:
        out.append((t, t + window_s))
        t += stride_s
    return out


def majority_label(labels: pd.Series) -> str | None:
    """Return the most-common non-null label, or None if everything is null/baseline."""
    if labels is None or labels.empty:
        return None
    s = labels.dropna().astype(str)
    s = s[s != ""]
    if s.empty:
        return None
    counts = s.value_counts()
    return counts.index[0]


def _run_inline_windowing_tests() -> None:
    # 60 s trace inclusive of t=60 so the last 15 s window [45, 60] fits.
    t = np.arange(0.0, 60.0 + 1.0 / 64.0, 1.0 / 64.0)
    ws = iter_windows(t, window_s=15.0, stride_s=5.0)
    assert ws[0] == (0.0, 15.0), ws[0]
    assert ws[-1][1] <= 60.0 + 1e-6, ws[-1]
    assert len(ws) == 10, f"expected 10 windows; got {len(ws)}"   # 0,5,10,...,45
    # Exclusive-end trace drops the last window.
    t_short = np.arange(0.0, 60.0, 1.0 / 64.0)
    ws_short = iter_windows(t_short, window_s=15.0, stride_s=5.0)
    assert len(ws_short) == 9, f"exclusive-end trace: expected 9 windows; got {len(ws_short)}"
    assert majority_label(pd.Series(["Happy", "Happy", "Sad"])) == "Happy"
    assert majority_label(pd.Series([None, None, None])) is None
    print("code-helpers-windowing inline tests: OK")


_run_inline_windowing_tests()
'''


# ───────────────────────── 9. code-helpers-aggregate ───────────────────
CODE_HELPERS_AGGREGATE = '''# The live contract: one window slice -> one feature vector.

@dataclass
class FeatureConfig:
    window_s: float = 15.0
    stride_s: float = 5.0
    eda_method: str = "lp_hp"      # or "cvxeda"
    seed: int = 42


def _slice_signal(per_signal: dict[str, pd.DataFrame], signal: str,
                  t0: float, t1: float) -> pd.DataFrame:
    df = per_signal.get(signal)
    if df is None or df.empty:
        return pd.DataFrame()
    return df[(df["timestamp_s"] >= t0) & (df["timestamp_s"] < t1)]


def compute_features_window(window_data: dict[str, object], cfg: FeatureConfig) -> dict[str, float]:
    """Compute every feature for one window. Stateless. No future samples.

    window_data keys (every key optional - missing signals -> NaN block):
      - "EDA":      DataFrame[timestamp_s, EDA_uS]                      @ 4 Hz
      - "BVP":      DataFrame[timestamp_s, BVP_nT]                      @ 64 Hz
      - "IBI":      DataFrame[timestamp_s, IBI_ms]                      event-based
      - "ST":       DataFrame[timestamp_s, ST_degC]                     @ 4 Hz
      - "ACC":      DataFrame[timestamp_s, ACC_X_g, ACC_Y_g, ACC_Z_g]   @ 32 Hz
      - "RR":       DataFrame[timestamp_s, RR_brpm]                     @ 1 Hz
      - "combined": DataFrame[timestamp_s, EDA_uS, BVP_nT, ..., sqi]    @ 64 Hz
                    (only used for cross-signal correlations + sqi quality)
    """
    feats: dict[str, float] = {}

    # --- EDA -------------------------------------------------------------
    eda_df = window_data.get("EDA")
    if isinstance(eda_df, pd.DataFrame) and not eda_df.empty:
        x = eda_df["EDA_uS"].to_numpy(dtype=float)
        scl, scr = decompose_eda(x, fs=SIGNAL_RATE_HZ["EDA"], method=cfg.eda_method)
        feats.update({f"eda_{k}": v for k, v in time_stats(x).items()})
        feats["eda_scl_slope"] = scl_slope(scl, fs=SIGNAL_RATE_HZ["EDA"])
        feats.update({f"eda_scr_{k}": v for k, v in scr_peaks(scr, fs=SIGNAL_RATE_HZ["EDA"]).items()})
        psd = psd_band_power(x, fs=SIGNAL_RATE_HZ["EDA"],
                             bands={"tonic": (0.0, 0.05), "phasic": (0.05, 0.5)})
        feats["eda_power_tonic"]      = psd["power_tonic"]
        feats["eda_power_phasic"]     = psd["power_phasic"]
        feats["eda_spectral_entropy"] = psd["spectral_entropy"]
    else:
        for k in ("mean", "std", "min", "max", "range", "median", "iqr", "mad", "skew", "kurtosis"):
            feats[f"eda_{k}"] = float("nan")
        feats.update({"eda_scl_slope": float("nan"), "eda_scr_n_peaks": float("nan"),
                      "eda_scr_mean_amp": float("nan"), "eda_scr_sum_amp": float("nan"),
                      "eda_scr_area": float("nan"), "eda_power_tonic": float("nan"),
                      "eda_power_phasic": float("nan"), "eda_spectral_entropy": float("nan")})

    # --- BVP / IBI -------------------------------------------------------
    ibi_df = window_data.get("IBI")
    if isinstance(ibi_df, pd.DataFrame) and not ibi_df.empty:
        ibi = ibi_df["IBI_ms"].to_numpy(dtype=float)
        ibi_t = ibi_df["timestamp_s"].to_numpy(dtype=float)
        feats["hr_bpm"] = hr_from_ibi(ibi)
        feats["hrv_rmssd"] = rmssd(ibi)
        feats["hrv_sdnn"]  = sdnn(ibi)
        feats["hrv_pnn50"] = pnn50(ibi)
        feats["ibi_mean"]   = float(np.nanmean(ibi)) if ibi.size else float("nan")
        feats["ibi_median"] = float(np.nanmedian(ibi)) if ibi.size else float("nan")
        feats["ibi_mad"]    = float(np.nanmedian(np.abs(ibi - np.nanmedian(ibi)))) if ibi.size else float("nan")
        psd_hrv = welch_lf_hf(ibi_t, ibi, window_s=cfg.window_s)
        for k in ("lf_power", "hf_power", "vlf_power", "lf_hf_ratio", "total_power"):
            feats[f"hrv_{k}"] = psd_hrv[k]
    else:
        feats.update({k: float("nan") for k in (
            "hr_bpm", "hrv_rmssd", "hrv_sdnn", "hrv_pnn50",
            "ibi_mean", "ibi_median", "ibi_mad",
            "hrv_lf_power", "hrv_hf_power", "hrv_vlf_power", "hrv_lf_hf_ratio", "hrv_total_power",
        )})
    bvp_df = window_data.get("BVP")
    if isinstance(bvp_df, pd.DataFrame) and not bvp_df.empty:
        bv = bvp_features = bvp_peak_features(bvp_df["BVP_nT"].to_numpy(dtype=float),
                                              fs=SIGNAL_RATE_HZ["BVP"])
        feats.update(bv)
    else:
        feats.update({"bvp_peak_count": float("nan"), "bvp_peak_amp_std": float("nan")})

    # --- ST --------------------------------------------------------------
    st_df = window_data.get("ST")
    if isinstance(st_df, pd.DataFrame) and not st_df.empty:
        feats.update(st_features(st_df["ST_degC"].to_numpy(dtype=float), fs=SIGNAL_RATE_HZ["ST"]))
    else:
        for k in ("mean", "std", "min", "max", "range", "median", "iqr", "mad", "skew", "kurtosis"):
            feats[f"st_{k}"] = float("nan")
        feats.update({"st_slope": float("nan"), "st_d_mean": float("nan"), "st_power_low": float("nan")})

    # --- ACC -------------------------------------------------------------
    acc_df = window_data.get("ACC")
    if isinstance(acc_df, pd.DataFrame) and not acc_df.empty:
        feats.update(acc_features(
            acc_df["ACC_X_g"].to_numpy(dtype=float),
            acc_df["ACC_Y_g"].to_numpy(dtype=float),
            acc_df["ACC_Z_g"].to_numpy(dtype=float),
            fs=SIGNAL_RATE_HZ["ACC"],
        ))
    else:
        for axis in ("x", "y", "z"):
            for k in ("mean", "std", "skew", "kurt"):
                feats[f"acc_{axis}_{k}"] = float("nan")
        for k in ("acc_mag_mean", "acc_mag_std", "acc_mag_rms", "acc_sma", "acc_activity",
                  "acc_zc_jerk", "acc_spectral_entropy", "acc_dom_freq",
                  "acc_power_0_3hz", "acc_power_3_8hz"):
            feats[k] = float("nan")

    # --- RR --------------------------------------------------------------
    rr_df = window_data.get("RR")
    if isinstance(rr_df, pd.DataFrame) and not rr_df.empty:
        feats.update(rr_features(rr_df["RR_brpm"].to_numpy(dtype=float),
                                 fs=SIGNAL_RATE_HZ["RR"], window_s=cfg.window_s))
    else:
        for k in ("mean", "std", "min", "max", "range", "median", "iqr", "mad", "skew", "kurtosis"):
            feats[f"rr_{k}"] = float("nan")
        feats.update({"rr_slope": float("nan"), "rr_brv": float("nan")})

    # --- Cross-signal ----------------------------------------------------
    feats.update(cross_correlations(window_data.get("combined"), feats.get("hr_bpm", float("nan"))))

    # --- Quality (from combined sqi if present) --------------------------
    cdf = window_data.get("combined")
    if isinstance(cdf, pd.DataFrame) and not cdf.empty and "sqi" in cdf.columns:
        sqi = cdf["sqi"].to_numpy(dtype=float)
        sqi = sqi[~np.isnan(sqi)]
        feats["sqi_mean"] = float(np.mean(sqi)) if sqi.size else float("nan")
        feats["sqi_min"]  = float(np.min(sqi))  if sqi.size else float("nan")
    else:
        feats["sqi_mean"] = float("nan")
        feats["sqi_min"]  = float("nan")

    return feats


# Cache the canonical feature-name order so M10 can verify schema stability.
def get_feature_schema(cfg: FeatureConfig | None = None) -> list[str]:
    """Compute features on a synthetic empty window to derive the column order."""
    if cfg is None:
        cfg = FeatureConfig()
    empty = {sig: pd.DataFrame() for sig in SIGNAL_NAMES}
    empty["combined"] = pd.DataFrame()
    return list(compute_features_window(empty, cfg).keys())


def _run_inline_aggregate_tests() -> None:
    cfg = FeatureConfig(window_s=15.0)
    schema = get_feature_schema(cfg)
    assert len(schema) > 50, f"expected >50 features; got {len(schema)}"
    # Stable order across calls.
    assert schema == get_feature_schema(cfg), "feature schema is not deterministic"
    # NaN-only window returns NaN-filled dict of the right shape.
    out = compute_features_window({s: pd.DataFrame() for s in SIGNAL_NAMES} | {"combined": pd.DataFrame()}, cfg)
    assert set(out.keys()) == set(schema), "NaN-only window changed the schema"
    print(f"code-helpers-aggregate inline tests: OK ({len(schema)} features)")


_run_inline_aggregate_tests()
'''


# ───────────────────────── 10. code-helpers-selection ──────────────────
CODE_HELPERS_SELECTION = '''# Variance + correlation + MI + RF importance pipeline.

def _feature_family(name: str) -> str:
    """Classify a feature name into one of the five plan families."""
    if name.startswith("corr_"):
        return "cross"
    if name.startswith("sqi_"):
        return "quality"
    tail = name.split("_", 1)[1] if "_" in name else ""
    if any(k in name for k in ("power", "spectral", "dom_freq", "psd")):
        return "freq"
    if name in {"hr_bpm"} or name.startswith(("hrv_", "eda_scl", "eda_scr",
                                              "ibi_", "bvp_")):
        if any(k in name for k in ("power", "lf_hf", "lf_power", "hf_power",
                                    "vlf_power", "total_power")):
            return "freq"
        return "first_degree"
    if tail in {"slope", "d_mean", "brv", "zc_jerk", "activity", "sma",
                "mag_rms", "mag_mean", "mag_std"} or "slope" in name:
        return "first_degree"
    return "time"


def _feature_signal(name: str) -> str:
    if name.startswith("eda_"):
        return "EDA"
    if name.startswith("bvp_"):
        return "BVP"
    if name.startswith("ibi_") or name.startswith("hrv_") or name == "hr_bpm":
        return "IBI"
    if name.startswith("st_"):
        return "ST"
    if name.startswith("acc_"):
        return "ACC"
    if name.startswith("rr_"):
        return "RR"
    if name.startswith("corr_"):
        return "cross"
    if name.startswith("sqi_"):
        return "quality"
    return "unknown"


def variance_filter(df: pd.DataFrame, eps: float = DEFAULT_VARIANCE_EPS) -> "list[str]":
    """Return columns whose std > eps after dropping NaN rows."""
    keep = []
    for col in df.columns:
        s = df[col].dropna()
        if s.size == 0:
            continue
        if float(np.std(s.to_numpy(), ddof=0)) > eps:
            keep.append(col)
    return keep


def correlation_filter(df: pd.DataFrame, importance: dict[str, float],
                       threshold: float = DEFAULT_CORR_THRESHOLD) -> "tuple[list[str], list[dict]]":
    """Greedy: for every pair > threshold abs(Pearson), drop the one with
    lower importance. Returns (kept_columns, dropped_pairs)."""
    cols = list(df.columns)
    if not cols:
        return [], []
    corr = df.corr(method="pearson", numeric_only=True).abs()
    dropped: list[str] = []
    drop_log: list[dict] = []
    seen: set[str] = set()
    for i, ci in enumerate(cols):
        if ci in dropped:
            continue
        for cj in cols[i + 1:]:
            if cj in dropped:
                continue
            r = float(corr.loc[ci, cj]) if ci in corr.index and cj in corr.columns else 0.0
            if not np.isnan(r) and r > threshold:
                # Drop the one with lower importance; ties broken alphabetically.
                imp_i = importance.get(ci, 0.0)
                imp_j = importance.get(cj, 0.0)
                loser = cj if (imp_i, ci) >= (imp_j, cj) else ci
                winner = ci if loser == cj else cj
                if loser in seen:
                    continue
                dropped.append(loser)
                seen.add(loser)
                drop_log.append({"keep": winner, "drop": loser, "abs_corr": r})
                if loser == ci:
                    break    # ci itself was dropped; move to next ci
    kept = [c for c in cols if c not in dropped]
    return kept, drop_log


def mi_rank(X: pd.DataFrame, y: pd.Series, *, seed: int) -> dict[str, float]:
    """Mutual information per feature against `y`. NaN cells imputed with 0
    so sklearn doesn't error on the per-window NaN bands."""
    if X.empty or y.empty:
        return {c: 0.0 for c in X.columns}
    Xf = X.fillna(0.0).to_numpy()
    yf = y.fillna("__none__").astype(str).to_numpy()
    try:
        mi = mutual_info_classif(Xf, yf, random_state=seed)
    except Exception:
        return {c: 0.0 for c in X.columns}
    return {c: float(v) for c, v in zip(X.columns, mi)}


def rf_rank(X: pd.DataFrame, y: pd.Series, *, seed: int,
            n_estimators: int = DEFAULT_RF_N_ESTIMATORS) -> dict[str, float]:
    """RandomForest feature_importances_."""
    if X.empty or y.empty:
        return {c: 0.0 for c in X.columns}
    Xf = X.fillna(0.0).to_numpy()
    yf = y.fillna("__none__").astype(str).to_numpy()
    try:
        rf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=1)
        rf.fit(Xf, yf)
        return {c: float(v) for c, v in zip(X.columns, rf.feature_importances_)}
    except Exception:
        return {c: 0.0 for c in X.columns}


def apply_selection(features_df: pd.DataFrame, label_col: str, *, partition_col: str,
                    seed: int, top_k: int = DEFAULT_TOP_K,
                    corr_threshold: float = DEFAULT_CORR_THRESHOLD) -> dict:
    """Run variance + correlation + MI + RF on the train partition.

    Returns dict with `kept`, `dropped_redundant`, `mi`, `rf`, `selected`,
    `train_rows_used`.
    """
    train_df = features_df[features_df[partition_col] == "train"]
    aux = {label_col, partition_col, "uid", "t_start", "t_end", "event_id", "category"}
    # Numeric cols only -- string metadata (e.g. psd_reason, rr_psd_reason) is carried
    # through for diagnostics but has no place in variance/corr/MI/RF math.
    feature_cols = [c for c in features_df.select_dtypes(include=[np.number]).columns
                    if c not in aux]
    X_train = train_df[feature_cols]
    y_train = train_df[label_col]
    keep_var = variance_filter(X_train)
    if not keep_var:
        return {"kept": [], "dropped_redundant": [], "mi": {}, "rf": {},
                "selected": [], "train_rows_used": int(len(train_df))}
    X_var = X_train[keep_var]
    mi = mi_rank(X_var, y_train, seed=seed)
    rf = rf_rank(X_var, y_train, seed=seed)
    importance = {c: float(mi.get(c, 0.0)) + float(rf.get(c, 0.0)) for c in keep_var}
    kept, drop_log = correlation_filter(X_var, importance, threshold=corr_threshold)
    if not kept:
        kept = keep_var[:]
    k = min(top_k, len(kept))
    top_mi = sorted(((c, mi.get(c, 0.0)) for c in kept), key=lambda kv: -kv[1])[:k]
    top_rf = sorted(((c, rf.get(c, 0.0)) for c in kept), key=lambda kv: -kv[1])[:k]
    selected = list(dict.fromkeys([c for c, _ in top_mi] + [c for c, _ in top_rf]))
    return {"kept": kept, "dropped_redundant": drop_log,
            "mi": mi, "rf": rf, "selected": selected,
            "train_rows_used": int(len(train_df))}


def build_feature_decisions(features_df: pd.DataFrame, selection: dict, *,
                             label_col: str = "target_label",
                             partition_col: str = "partition",
                             corr_threshold: float = DEFAULT_CORR_THRESHOLD,
                             top_k: int = DEFAULT_TOP_K) -> pd.DataFrame:
    """One row per numeric feature explaining the selection outcome.

    Columns:
      name, signal, family, modality, status ("selected"|"rejected"),
      reason ("top_k"|"below_top_k"|"correlated"|"low_variance"|"unknown"),
      detail (human sentence), mi, rf, combined, mi_rank, rf_rank,
      corr_partner, abs_corr.

    Derived entirely from the dict returned by `apply_selection` plus the
    features frame so every rejection is traceable back to the filter that
    removed it.
    """
    aux = {label_col, partition_col, "uid", "t_start", "t_end", "event_id",
           "category"}
    numeric_cols = [c for c in features_df.select_dtypes(include=[np.number]).columns
                    if c not in aux]
    kept_after_corr = set(selection.get("kept", []))
    dropped_pairs = selection.get("dropped_redundant", []) or []
    corr_map = {d["drop"]: (d["keep"], float(d["abs_corr"])) for d in dropped_pairs}
    mi = selection.get("mi", {}) or {}
    rf = selection.get("rf", {}) or {}
    selected = set(selection.get("selected", []))

    mi_kept = sorted(((c, float(mi.get(c, 0.0))) for c in kept_after_corr),
                      key=lambda kv: -kv[1])
    rf_kept = sorted(((c, float(rf.get(c, 0.0))) for c in kept_after_corr),
                      key=lambda kv: -kv[1])
    mi_rank_map = {c: i + 1 for i, (c, _) in enumerate(mi_kept)}
    rf_rank_map = {c: i + 1 for i, (c, _) in enumerate(rf_kept)}

    rows = []
    for name in numeric_cols:
        signal_ = _feature_signal(name)
        family = _feature_family(name)
        modality = SIGNAL_TO_MODALITY.get(signal_.upper(), "other")
        has_score = (name in mi) or (name in rf)
        mi_s = float(mi.get(name, 0.0)) if has_score else float("nan")
        rf_s = float(rf.get(name, 0.0)) if has_score else float("nan")
        comb_parts = [v for v in (mi_s, rf_s) if not np.isnan(v)]
        comb = float(sum(comb_parts)) if comb_parts else float("nan")
        partner, abs_c = "", float("nan")

        if name in selected:
            status, reason = "selected", "top_k"
            mi_r = mi_rank_map.get(name, None)
            rf_r = rf_rank_map.get(name, None)
            detail = (f"union of top-{top_k} MI (rank #{mi_r}) and top-{top_k} "
                      f"RF (rank #{rf_r}) on the train partition.")
        elif name in kept_after_corr:
            status, reason = "rejected", "below_top_k"
            mi_r = mi_rank_map.get(name, None)
            rf_r = rf_rank_map.get(name, None)
            detail = (f"survived variance + correlation but ranked below top-{top_k} "
                      f"on both MI (#{mi_r}) and RF (#{rf_r}) so excluded from "
                      f"selected_features and sequence_X.")
        elif name in corr_map:
            status, reason = "rejected", "correlated"
            partner, abs_c = corr_map[name]
            detail = (f"abs Pearson = {abs_c:.3f} > {corr_threshold:.2f} with "
                      f"higher-importance feature '{partner}'; the lower-importance "
                      "member of every redundant pair is dropped.")
        elif has_score:
            status, reason = "rejected", "unknown"
            detail = ("scored by MI/RF but not present in the kept-after-correlation "
                      "pool and not logged in the drop list -- investigate.")
        else:
            status, reason = "rejected", "low_variance"
            detail = (f"std on the train partition <= {DEFAULT_VARIANCE_EPS:.0e}, so "
                      "the feature carries no discriminative signal (often a PSD "
                      "column that emitted NaN for every short window).")

        rows.append({
            "name": name, "signal": signal_, "family": family,
            "modality": modality, "status": status, "reason": reason,
            "detail": detail,
            "mi": mi_s, "rf": rf_s, "combined": comb,
            "mi_rank": mi_rank_map.get(name, None),
            "rf_rank": rf_rank_map.get(name, None),
            "corr_partner": partner, "abs_corr": abs_c,
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        # Selected first, then correlated drops, then below_top_k, then low_variance.
        order = {"top_k": 0, "correlated": 1, "below_top_k": 2,
                 "low_variance": 3, "unknown": 4}
        out = out.assign(_k=out["reason"].map(order).fillna(5)).sort_values(
            by=["_k", "combined"], ascending=[True, False]).drop(columns="_k")
    return out.reset_index(drop=True)


def _run_inline_selection_tests() -> None:
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "eda_mean":         rng.standard_normal(n),
        "eda_const":        np.zeros(n),                                      # variance-filtered
        "eda_redundant":    None,
        "bvp_noise1":       rng.standard_normal(n),
        "bvp_noise2":       rng.standard_normal(n),
        "target_label":     rng.choice(["a", "b"], size=n),
        "partition":        ["train"] * 160 + ["val"] * 20 + ["test"] * 20,
        "uid":              ["u_001"] * n,
        "t_start":          np.arange(n, dtype=float),
        "t_end":            np.arange(n, dtype=float) + 1.0,
        "event_id":         [None] * n,
        "category":         ["baseline"] * n,
    })
    df["eda_redundant"] = df["eda_mean"] + 1e-9 * rng.standard_normal(n)   # > 0.95 corr
    res = apply_selection(df, "target_label", partition_col="partition",
                          seed=42, top_k=10)
    assert "eda_const" not in res["kept"], "variance filter failed"
    assert any(d["drop"] in {"eda_mean", "eda_redundant"} for d in res["dropped_redundant"]),         f"correlation filter did not drop a redundant pair: {res['dropped_redundant']}"
    assert len(res["selected"]) > 0, res

    dec = build_feature_decisions(df, res, label_col="target_label",
                                   partition_col="partition", top_k=10)
    assert set(dec["status"].unique()).issubset({"selected", "rejected"}), dec
    reasons = set(dec["reason"].unique())
    assert "low_variance" in reasons, reasons
    assert "correlated" in reasons, reasons
    assert dec.loc[dec["name"] == "eda_const", "reason"].iloc[0] == "low_variance"
    # Every numeric feature (except aux) appears exactly once.
    numeric = {c for c in df.select_dtypes(include=[np.number]).columns
               if c not in {"target_label", "partition", "uid", "t_start",
                            "t_end", "event_id", "category"}}
    assert set(dec["name"]) == numeric, (set(dec["name"]) ^ numeric)
    print("code-helpers-selection inline tests: OK")


_run_inline_selection_tests()
'''


# ───────────────────────── 11. code-helpers-sequence ───────────────────
CODE_HELPERS_SEQUENCE = '''# Build (X, y_now, y_next1min) sequences for the M10 prediction head.

def _label_one_hot(label: str | None) -> np.ndarray:
    out = np.zeros(len(EMOTION_LABELS), dtype=np.int8)
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return out
    if label in EMOTION_LABELS:
        out[EMOTION_LABELS.index(label)] = 1
    return out


def _labels_in_horizon(features_df: pd.DataFrame, t_a: float, horizon_s: float) -> np.ndarray:
    """Multi-label binary: 1 if emotion appears in any window with t_start in [t_a, t_a + horizon_s]."""
    hi = t_a + horizon_s
    sel = features_df[(features_df["t_start"] >= t_a) & (features_df["t_start"] < hi)]
    out = np.zeros(len(EMOTION_LABELS), dtype=np.int8)
    if sel.empty:
        return out
    for lbl in sel["target_label"].dropna().astype(str).unique():
        if lbl in EMOTION_LABELS:
            out[EMOTION_LABELS.index(lbl)] = 1
    return out


def build_sequences(features_df: pd.DataFrame, *, lookback_s: float, horizon_s: float,
                    window_s: float, selected_features: "list[str]") -> dict[str, np.ndarray]:
    """Produce X, y_now, y_next1min, uid, t_anchor, partition - per-user, no leakage."""
    lookback_n = int(round(lookback_s / window_s))
    horizon_n  = int(round(horizon_s / window_s))
    if lookback_n <= 0:
        return {"X": np.zeros((0, 0, len(selected_features)), dtype=float),
                "y_now": np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                "y_next1min": np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                "uid": np.array([], dtype=object),
                "t_anchor": np.array([], dtype=float),
                "partition": np.array([], dtype=object)}
    keep_cols = [c for c in selected_features if c in features_df.columns]
    if not keep_cols:
        return {"X": np.zeros((0, lookback_n, 0), dtype=float),
                "y_now": np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                "y_next1min": np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                "uid": np.array([], dtype=object),
                "t_anchor": np.array([], dtype=float),
                "partition": np.array([], dtype=object)}
    Xs, y_now, y_next, uids, anchors, parts = [], [], [], [], [], []
    for uid, sub in features_df.groupby("uid"):
        sub = sub.sort_values("t_start").reset_index(drop=True)
        if len(sub) < lookback_n + horizon_n:
            continue
        for i in range(lookback_n - 1, len(sub) - horizon_n):
            lookback = sub.iloc[i - lookback_n + 1: i + 1]
            blk = lookback[keep_cols].to_numpy(dtype=float)
            # Drop sequences with a fully-NaN window.
            if np.isnan(blk).all(axis=1).any():
                continue
            t_a = float(sub.iloc[i]["t_start"])
            anchor_label = sub.iloc[i].get("target_label")
            Xs.append(blk)
            y_now.append(_label_one_hot(anchor_label if isinstance(anchor_label, str) else None))
            y_next.append(_labels_in_horizon(sub, t_a + window_s, horizon_s))
            uids.append(uid)
            anchors.append(t_a)
            parts.append(str(sub.iloc[i].get("partition", "train")))
    if not Xs:
        return {"X": np.zeros((0, lookback_n, len(keep_cols)), dtype=float),
                "y_now": np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                "y_next1min": np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                "uid": np.array([], dtype=object),
                "t_anchor": np.array([], dtype=float),
                "partition": np.array([], dtype=object)}
    return {"X": np.stack(Xs, axis=0),
            "y_now": np.stack(y_now, axis=0),
            "y_next1min": np.stack(y_next, axis=0),
            "uid": np.array(uids, dtype=object),
            "t_anchor": np.array(anchors, dtype=float),
            "partition": np.array(parts, dtype=object)}


def _run_inline_sequence_tests() -> None:
    n = 60
    df = pd.DataFrame({
        "uid":          ["u_001"] * n,
        "t_start":      np.arange(n, dtype=float) * 15.0,
        "t_end":        np.arange(n, dtype=float) * 15.0 + 15.0,
        "f_a":          np.arange(n, dtype=float),
        "f_b":          np.arange(n, dtype=float) * -1.0,
        "target_label": ["Happy"] * 30 + ["Sad"] * 30,
        "event_id":     [None] * n,
        "category":     ["baseline"] * n,
        "partition":    ["train"] * n,
    })
    seq = build_sequences(df, lookback_s=180.0, horizon_s=60.0, window_s=15.0,
                          selected_features=["f_a", "f_b"])
    assert seq["X"].shape[1] == 12, seq["X"].shape
    assert seq["X"].shape[2] == 2, seq["X"].shape
    assert seq["y_next1min"].shape[1] == 13, seq["y_next1min"].shape
    assert seq["X"].shape[0] > 0, "expected at least one sequence"
    print(f"code-helpers-sequence inline tests: OK ({seq['X'].shape[0]} sequences)")


_run_inline_sequence_tests()
'''


# ────────────────────────── 12. code-helpers-fusion ────────────────────
CODE_HELPERS_FUSION = '''# Feature-level vs decision-level fusion helpers.

_FEATURE_PREFIX_TO_MODALITY = {
    "eda_": "EDA",
    "hr_": "BVP_IBI", "hrv_": "BVP_IBI", "ibi_": "BVP_IBI", "bvp_": "BVP_IBI",
    "st_":  "ST",
    "acc_": "ACC",
    "rr_":  "RR",
    "corr_": "cross",
    "sqi_": "quality",
}

AUX_COLS = ("uid", "t_start", "t_end", "target_label", "event_id", "category", "partition")


def feature_to_modality(name: str) -> str:
    for pref, mod in _FEATURE_PREFIX_TO_MODALITY.items():
        if name.startswith(pref):
            return mod
    return "other"


def to_feature_level(features_df: pd.DataFrame, selected: "list[str]") -> pd.DataFrame:
    """Single fused parquet: aux cols + every selected feature, in order."""
    cols = list(AUX_COLS) + [c for c in selected if c in features_df.columns]
    cols = [c for c in cols if c in features_df.columns]
    return features_df[cols].copy()


def to_decision_level(features_df: pd.DataFrame, selected: "list[str]") -> dict[str, pd.DataFrame]:
    """Group selected features by modality. Every block keeps the aux columns."""
    blocks: dict[str, list[str]] = {}
    for c in selected:
        if c not in features_df.columns:
            continue
        mod = feature_to_modality(c)
        blocks.setdefault(mod, []).append(c)
    out: dict[str, pd.DataFrame] = {}
    for mod, cols in blocks.items():
        keep = [c for c in AUX_COLS if c in features_df.columns] + cols
        out[mod] = features_df[keep].copy()
    return out
'''


# ─────────────────────────── 13. code-helpers-viz ──────────────────────
CODE_HELPERS_VIZ = '''import plotly.graph_objects as go
import plotly.express as px


def fig_feature_distribution(features_df: pd.DataFrame, signal_prefix: str,
                              top_n: int = 6) -> go.Figure:
    """Histogram per feature for one signal block, faceted via subplots."""
    cols = [c for c in features_df.columns if c.startswith(signal_prefix)][:top_n]
    fig = go.Figure()
    if not cols:
        fig.add_annotation(text=f"No features starting with '{signal_prefix}'",
                           showarrow=False, x=0.5, y=0.5)
        return fig
    for c in cols:
        vals = features_df[c].dropna().to_numpy()
        if vals.size == 0:
            continue
        fig.add_trace(go.Histogram(x=vals, name=c, opacity=0.6, nbinsx=30))
    fig.update_layout(barmode="overlay", title=f"{signal_prefix}* feature distributions",
                      height=420, margin=dict(l=40, r=20, t=50, b=40))
    return fig


def fig_importance_bar(importance: dict[str, float], top_k: int = 20,
                        title: str = "Feature importance") -> go.Figure:
    items = sorted(importance.items(), key=lambda kv: -kv[1])[:top_k]
    if not items:
        f = go.Figure()
        f.add_annotation(text="(no importance data)", showarrow=False, x=0.5, y=0.5)
        return f
    names, values = zip(*items)
    fig = go.Figure(go.Bar(x=list(values), y=list(names), orientation="h"))
    fig.update_layout(title=title, height=max(400, 24 * len(items)),
                      margin=dict(l=180, r=20, t=50, b=40),
                      xaxis_title="importance",
                      yaxis=dict(autorange="reversed"))
    return fig


def fig_correlation_heatmap(corr_df: pd.DataFrame, top_n: int = 40,
                             title: str = "Feature correlations") -> go.Figure:
    if corr_df.empty:
        f = go.Figure()
        f.add_annotation(text="(no correlation data)", showarrow=False, x=0.5, y=0.5)
        return f
    cols = list(corr_df.columns)[:top_n]
    sub = corr_df.loc[cols, cols].abs()
    fig = px.imshow(sub, color_continuous_scale="RdBu_r", aspect="auto",
                    zmin=0, zmax=1, title=title)
    fig.update_layout(height=620, margin=dict(l=120, r=20, t=50, b=120))
    return fig


def fig_sequence_demo(seq_X: np.ndarray, seq_y_next: np.ndarray, uid: str) -> go.Figure:
    """First sequence for `uid`: heatmap of the lookback features + y_next1min bar."""
    if seq_X.shape[0] == 0:
        f = go.Figure()
        f.add_annotation(text=f"(no sequences for {uid})", showarrow=False, x=0.5, y=0.5)
        return f
    block = seq_X[0]                                  # (lookback_n, n_features)
    fig = go.Figure(go.Heatmap(z=block, colorscale="Viridis"))
    bits = seq_y_next[0]
    on = [EMOTION_LABELS[i] for i, v in enumerate(bits) if v]
    fig.update_layout(
        title=f"sequence demo - {uid} - y_next1min: {on or 'none'}",
        xaxis_title="feature index",
        yaxis_title="lookback step",
        height=440, margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def fig_to_div(fig: go.Figure, *, full_html: bool = False) -> str:
    return fig.to_html(include_plotlyjs="cdn" if full_html else False,
                       full_html=full_html, default_width="100%")


def fig_save_standalone(fig: go.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(fig.to_html(include_plotlyjs="cdn", full_html=True), encoding="utf-8")
    os.replace(tmp, path)
'''


# ────────────────────────── 14. code-helpers-report ────────────────────
CODE_HELPERS_REPORT = '''import jinja2

REPORT_TEMPLATE = jinja2.Template("""
<!doctype html><html><head><meta charset="utf-8">
<title>M7 Feature report - {{ run_id }}</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; max-width: 1280px; margin: 1em auto; padding: 0 1em; }
  h1, h2, h3 { color: #2c3e50; }
  table { border-collapse: collapse; margin: 1em 0; font-size: 0.9em; }
  th, td { border: 1px solid #ccc; padding: 4px 8px; }
  th { background: #f5f5f5; }
  .meta { color: #666; font-size: 0.9em; }
  .section { margin: 2em 0; padding-top: 1em; border-top: 2px solid #eee; }
  .figure { margin: 1em 0; }
</style></head><body>
<h1>M7 Feature report</h1>
<div class="meta">
  <b>Run:</b> {{ run_id }} &nbsp; | &nbsp;
  <b>Feature set:</b> {{ feature_id }} &nbsp; | &nbsp;
  <b>Eligible users:</b> {{ n_users }} &nbsp; | &nbsp;
  <b>Created:</b> {{ created_at }}
</div>

<div class="section">
<h2>Window configuration</h2>
<table>
<tr><th>window_s</th><th>n_windows</th><th>n_features</th><th>n_selected</th><th>n_sequences</th></tr>
{% for w in windows %}
<tr><td>{{ w.window_s }}</td><td>{{ w.n_windows }}</td><td>{{ w.n_features }}</td>
    <td>{{ w.n_selected }}</td><td>{{ w.n_sequences }}</td></tr>
{% endfor %}
</table>
</div>

<div class="section">
<h2>Top-20 feature importance ({{ default_window_s }} s windows)</h2>
<div class="figure">{{ fig_importance|safe }}</div>
</div>

<div class="section">
<h2>Selected-feature correlation heatmap ({{ default_window_s }} s windows)</h2>
<div class="figure">{{ fig_corr|safe }}</div>
</div>

<div class="section">
<h2>EDA feature distributions</h2>
<div class="figure">{{ fig_eda_dist|safe }}</div>
</div>

<div class="section">
<h2>BVP / IBI feature distributions</h2>
<div class="figure">{{ fig_hrv_dist|safe }}</div>
</div>

<div class="section">
<h2>Sequence demo (first sequence per user)</h2>
{{ fig_seq|safe }}
</div>

<div class="section">
<h2>Live-data contract</h2>
<p>Every feature is computed by <code>compute_features_window(window_data, cfg)</code>
- a stateless function of one window slice. M10 calls the same function with
the trailing <code>window_s</code> of buffered live samples. PSD-band features
that need &gt;= 60 s emit NaN with <code>reason = "insufficient_data_for_psd"</code>
in production, identical to the training-time NaN.</p>
</div>

</body></html>
""")


def render_feature_report(*, run_id: str, feature_id: str, n_users: int,
                          windows: list[dict], default_window_s: int,
                          fig_importance: str, fig_corr: str,
                          fig_eda_dist: str, fig_hrv_dist: str,
                          fig_seq_html: str) -> str:
    return REPORT_TEMPLATE.render(
        run_id=run_id, feature_id=feature_id, n_users=n_users,
        windows=windows, default_window_s=default_window_s,
        created_at=datetime.now(timezone.utc).isoformat(),
        fig_importance=fig_importance, fig_corr=fig_corr,
        fig_eda_dist=fig_eda_dist, fig_hrv_dist=fig_hrv_dist,
        fig_seq=fig_seq_html,
    )
'''


# ────────────────────────────── 15. md-menu ────────────────────────────
MD_MENU = """## Run M7

Pick a run that already has M6 `preprocessed/` overlays. Choose the window sizes you want produced (both 15 s and 30 s by default), set the lookback / horizon for the sequence task, and pick the EDA decomposition method (LP/HP is fast and dependency-free; cvxEDA is gold-standard but slower)."""


# ─────────────────────────── 16. code-menu ─────────────────────────────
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
stride_tx = widgets.FloatText(value=DEFAULT_STRIDE_S, description="stride s:",
                              layout=widgets.Layout(width="200px"))
lookback_tx = widgets.FloatText(value=DEFAULT_LOOKBACK_S, description="lookback s:",
                                layout=widgets.Layout(width="200px"))
horizon_tx = widgets.FloatText(value=DEFAULT_HORIZON_S, description="horizon s:",
                               layout=widgets.Layout(width="200px"))
seed_tx = widgets.IntText(value=DEFAULT_SEED, description="seed:",
                          layout=widgets.Layout(width="200px"))

eda_method = widgets.RadioButtons(
    options=[("LP/HP (fast, default)", "lp_hp"), ("cvxEDA (slow, gold-standard)", "cvxeda")],
    value="lp_hp",
    description="EDA decomp:",
)
corr_thresh_tx = widgets.FloatText(value=DEFAULT_CORR_THRESHOLD,
                                    description="corr drop:",
                                    layout=widgets.Layout(width="220px"))
top_k_tx = widgets.IntText(value=DEFAULT_TOP_K, description="top-K:",
                            layout=widgets.Layout(width="200px"))
adv_box = widgets.VBox([eda_method, corr_thresh_tx, top_k_tx])
adv_accordion = widgets.Accordion(children=[adv_box])
adv_accordion.set_title(0, "Advanced")
adv_accordion.selected_index = None

submit_btn = widgets.Button(description="Run M7", button_style="primary", icon="play")
skip_btn   = widgets.Button(description="Skip M7", button_style="warning", icon="forward")
menu_out   = widgets.Output()


def _on_submit(_):
    with menu_out:
        clear_output()
        try:
            global M7_MODE, M7_RUN_ID, M7_WINDOWS, M7_STRIDE_S
            global M7_LOOKBACK_S, M7_HORIZON_S, M7_SEED
            global M7_EDA_METHOD, M7_CORR_THRESHOLD, M7_TOP_K
            M7_MODE = "run"
            M7_RUN_ID = run_dd.value
            M7_WINDOWS = list(windows_sel.value) or list(WINDOW_CHOICES)
            M7_STRIDE_S = float(stride_tx.value)
            M7_LOOKBACK_S = float(lookback_tx.value)
            M7_HORIZON_S = float(horizon_tx.value)
            M7_SEED = int(seed_tx.value)
            M7_EDA_METHOD = str(eda_method.value)
            M7_CORR_THRESHOLD = float(corr_thresh_tx.value)
            M7_TOP_K = int(top_k_tx.value)
            print(f"M7_RUN_ID    = {M7_RUN_ID}")
            print(f"windows      = {M7_WINDOWS}")
            print(f"stride       = {M7_STRIDE_S}  lookback = {M7_LOOKBACK_S}  horizon = {M7_HORIZON_S}")
            print(f"eda_method   = {M7_EDA_METHOD}")
            print(f"corr / top-K = {M7_CORR_THRESHOLD} / {M7_TOP_K}")
        except Exception as e:
            print(f"error: {e}")


def _on_skip(_):
    with menu_out:
        clear_output()
        global M7_MODE
        M7_MODE = "skip"
        print("M7 skipped - pipeline will continue without features.")


submit_btn.on_click(_on_submit)
skip_btn.on_click(_on_skip)

display(
    run_dd, windows_sel, stride_tx, lookback_tx, horizon_tx, seed_tx,
    adv_accordion, widgets.HBox([submit_btn, skip_btn]), menu_out,
)
'''


# ──────────────────────── 17. code-menu-fallback ───────────────────────
CODE_MENU_FALLBACK = '''def _count_eligible_users_m7(run_path: Path) -> int:
    if not run_path.exists():
        return 0
    n = 0
    required = {"EDA.csv", "BVP.csv", "IBI.csv", "ST.csv", "ACC.csv", "RR.csv",
                "combined.csv", "metadata.json"}
    for ud in run_path.iterdir():
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        pp = ud / "preprocessed"
        if not pp.is_dir():
            continue
        present = {f.name for f in pp.iterdir() if f.is_file()}
        if required.issubset(present):
            n += 1
    return n


if globals().get("M7_MODE") == "skip":
    M7_SKIPPED = True
    print("M7 skipped by researcher.")
elif globals().get("M7_MODE") is None:
    chosen = None
    for cand in _run_candidates:
        if _count_eligible_users_m7(RUNS_ROOT / cand) >= MIN_USERS_FOR_RUN:
            chosen = cand
            break
    if chosen is None:
        M7_SKIPPED = True
        print(
            f"M7 headless fallback: no run on disk has >= {MIN_USERS_FOR_RUN} "
            "user(s) under preprocessed/; skipping M7. Run M6 first."
        )
    else:
        M7_MODE = "run"
        M7_RUN_ID = chosen
        M7_WINDOWS = list(WINDOW_CHOICES)
        M7_STRIDE_S = DEFAULT_STRIDE_S
        M7_LOOKBACK_S = DEFAULT_LOOKBACK_S
        M7_HORIZON_S  = DEFAULT_HORIZON_S
        M7_SEED = DEFAULT_SEED
        M7_EDA_METHOD = "lp_hp"
        M7_CORR_THRESHOLD = DEFAULT_CORR_THRESHOLD
        M7_TOP_K = DEFAULT_TOP_K
        M7_SKIPPED = False
        print(f"M7 menu not submitted - headless fallback on {M7_RUN_ID}.")
else:
    M7_SKIPPED = False
    print(f"using M7_RUN_ID={M7_RUN_ID}")
'''


# ─────────────────────────── 18. code-load ─────────────────────────────
CODE_LOAD = '''if M7_SKIPPED:
    print("(code-load skipped - M7 not running.)")
    eligible: list[dict] = []
    run_folder: Path | None = None
    partition_source: str = "none"
    partition_map: dict[str, str] = {}
else:
    run_folder = RUNS_ROOT / M7_RUN_ID
    if not run_folder.exists():
        raise RuntimeError(f"run folder not found: {run_folder}")
    # Look for an M4 split to inherit partition info from.
    partition_source = "m7_internal"
    partition_map = {}
    splits_root = run_folder / "splits"
    if splits_root.exists():
        latest_split = sorted(splits_root.glob("SPLIT-*"))
        if latest_split:
            mp = latest_split[-1] / "manifest.json"
            if mp.exists():
                try:
                    sp_man = json.loads(mp.read_text())
                    users_by_phase = sp_man.get("global", {}).get("users", {})
                    for phase, uids in users_by_phase.items():
                        for u in uids:
                            partition_map[u] = phase
                    if partition_map:
                        partition_source = "m4"
                        print(f"inherited partition from M4 SPLIT-* ({len(partition_map)} users)")
                except Exception as ex:
                    print(f"WARN: could not parse M4 manifest ({ex!r}); will use M7-internal split")

    # Per-user load.
    eligible = []
    skipped: list[tuple[str, str]] = []
    for ud in sorted(run_folder.iterdir()):
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        pp = ud / "preprocessed"
        if not pp.exists():
            skipped.append((ud.name, "no preprocessed/ overlay"))
            continue
        try:
            pdata = {}
            for sig in SIGNAL_NAMES:
                fp = pp / f"{sig}.csv"
                if not fp.exists() or fp.stat().st_size == 0:
                    raise FileNotFoundError(fp)
                pdata[sig] = pd.read_csv(fp)
            comb_fp = pp / "combined.csv"
            comb = pd.read_csv(comb_fp)
            meta = json.loads((pp / "metadata.json").read_text())
        except Exception as ex:
            skipped.append((ud.name, f"load failed: {ex!r}"))
            continue
        eligible.append({
            "user_id":  ud.name,
            "pp_dir":   pp,
            "per_signal": pdata,
            "combined": comb,
            "metadata": meta,
            "qc":       meta.get("qc", {}),
        })

    # M7-internal partition fallback if M4 didn't supply one.
    if partition_source == "m7_internal":
        rng = np.random.default_rng(M7_SEED)
        uids = [u["user_id"] for u in eligible]
        rng.shuffle(uids)
        n_train = max(1, int(round(0.8 * len(uids))))
        for i, u in enumerate(uids):
            partition_map[u] = "train" if i < n_train else "val"
        print(f"M7-internal partition: {n_train} train / {len(uids) - n_train} val (no test)")

    print(f"eligible: {len(eligible)} user(s); skipped: {len(skipped)}")
    for uid, reason in skipped:
        print(f"  - {uid}: {reason}")
'''


# ──────────────────────── 19. md-eligibility ───────────────────────────
MD_ELIGIBILITY = """## Eligibility

A user is eligible for M7 iff `preprocessed/` contains all six per-signal CSVs (`EDA.csv`, `BVP.csv`, `IBI.csv`, `ST.csv`, `ACC.csv`, `RR.csv`) plus `combined.csv` and a parseable `metadata.json`. Skipped users are listed above with a reason."""


# ─────────────────────── 20. code-eligibility ──────────────────────────
CODE_ELIGIBILITY = '''if M7_SKIPPED or not eligible:
    print("(code-eligibility skipped or no eligible users.)")
else:
    rows = []
    for u in eligible:
        rows.append({
            "user_id":   u["user_id"],
            "partition": partition_map.get(u["user_id"], "train"),
            "n_combined_rows": len(u["combined"]),
            "is_annotated":    bool(u["metadata"].get("is_annotated", False)),
        })
    elig_df = pd.DataFrame(rows)
    display(elig_df)
'''


# ────────────────────────────── 21. md-clean ───────────────────────────
MD_EXTRACT = """## Extract features

For each eligible user and each chosen window size, we:
1. Slide a `window_s` window with `stride_s` step across the source `combined.csv` timeline.
2. For each window, slice every per-signal CSV to that interval and call `compute_features_window`.
3. Resolve `target_label` per window via the majority-vote rule (matches M4's `label_strategy="majority"`).
4. Stamp `partition` from the M4 split (or M7-internal fallback) and append the row.

Windows where the slice contains zero non-NaN samples for every signal are dropped (`n_windows_dropped`).
"""


# ─────────────────────────── 22. code-extract ──────────────────────────
CODE_EXTRACT = '''_features_by_window: dict[int, pd.DataFrame] = {}
_extract_qc: dict[str, dict] = {}

if M7_SKIPPED or not eligible:
    print("(code-extract skipped.)")
else:
    for window_s in M7_WINDOWS:
        cfg = FeatureConfig(window_s=float(window_s), stride_s=float(M7_STRIDE_S),
                            eda_method=M7_EDA_METHOD, seed=int(M7_SEED))
        all_rows: list[dict] = []
        for u in eligible:
            uid = u["user_id"]
            comb = u["combined"]
            t_arr = comb["timestamp_s"].to_numpy(dtype=float)
            wins = iter_windows(t_arr, window_s=float(window_s), stride_s=float(M7_STRIDE_S))
            n_in = len(wins)
            n_dropped = 0
            for t0, t1 in wins:
                slc_combined = comb[(comb["timestamp_s"] >= t0) & (comb["timestamp_s"] < t1)]
                window_data: dict[str, object] = {"combined": slc_combined}
                for sig in SIGNAL_NAMES:
                    df = u["per_signal"].get(sig, pd.DataFrame())
                    if df is None or df.empty:
                        window_data[sig] = pd.DataFrame()
                        continue
                    window_data[sig] = df[(df["timestamp_s"] >= t0) & (df["timestamp_s"] < t1)]
                feats = compute_features_window(window_data, cfg)
                # Drop window iff every numeric feature is NaN.
                if all(np.isnan(v) if isinstance(v, float) else False for v in feats.values()):
                    n_dropped += 1
                    continue
                row = {
                    "uid":          uid,
                    "t_start":      float(t0),
                    "t_end":        float(t1),
                    "target_label": majority_label(slc_combined.get("target_label", pd.Series(dtype=str))),
                    "event_id":     None,
                    "category":     "baseline",
                    "partition":    partition_map.get(uid, "train"),
                }
                if "event_id" in slc_combined.columns:
                    ids = slc_combined["event_id"].dropna().astype(str)
                    row["event_id"] = ids.iloc[0] if not ids.empty else None
                if "category" in slc_combined.columns:
                    cats = slc_combined["category"].dropna().astype(str)
                    if not cats.empty:
                        row["category"] = cats.iloc[0]
                row.update(feats)
                all_rows.append(row)
            _extract_qc.setdefault(uid, {})[f"window_{window_s}s"] = {
                "n_windows_in":      n_in,
                "n_windows_dropped": n_dropped,
                "n_windows_kept":    n_in - n_dropped,
            }
        df = pd.DataFrame(all_rows)
        _features_by_window[int(window_s)] = df
        print(f"window_s={window_s}: {len(df)} rows across {df['uid'].nunique() if not df.empty else 0} user(s)")
'''


# ─────────────────────────── 23. code-select ───────────────────────────
CODE_SELECT = '''_selection_by_window: dict[int, dict] = {}

if M7_SKIPPED or not _features_by_window:
    print("(code-select skipped.)")
else:
    for window_s, df in _features_by_window.items():
        if df.empty:
            _selection_by_window[int(window_s)] = {"selected": [], "kept": [],
                                                    "dropped_redundant": [],
                                                    "mi": {}, "rf": {},
                                                    "train_rows_used": 0}
            continue
        res = apply_selection(df, label_col="target_label",
                              partition_col="partition",
                              seed=int(M7_SEED), top_k=int(M7_TOP_K),
                              corr_threshold=float(M7_CORR_THRESHOLD))
        _selection_by_window[int(window_s)] = res
        print(f"window_s={window_s}: kept={len(res['kept'])}  "
              f"dropped_corr={len(res['dropped_redundant'])}  "
              f"selected={len(res['selected'])}  "
              f"train_rows={res['train_rows_used']}")
'''


# ─────────────────────────── 24. code-fusion ───────────────────────────
CODE_FUSION = '''_fusion_by_window: dict[int, dict] = {}

if M7_SKIPPED or not _features_by_window:
    print("(code-fusion skipped.)")
else:
    for window_s, df in _features_by_window.items():
        sel = _selection_by_window.get(int(window_s), {}).get("selected", [])
        feat_level = to_feature_level(df, sel)
        dec_level  = to_decision_level(df, sel)
        _fusion_by_window[int(window_s)] = {"feature_level": feat_level,
                                             "decision_level": dec_level}
        print(f"window_s={window_s}: feature_level rows={len(feat_level)}  "
              f"decision_level modalities={list(dec_level.keys())}")
'''


# ────────────────────────── 25. code-sequence ──────────────────────────
CODE_SEQUENCE = '''_sequences_by_window: dict[int, dict] = {}

if M7_SKIPPED or not _features_by_window:
    print("(code-sequence skipped.)")
else:
    for window_s, df in _features_by_window.items():
        sel = _selection_by_window.get(int(window_s), {}).get("selected", [])
        if not sel or df.empty:
            _sequences_by_window[int(window_s)] = build_sequences(
                df, lookback_s=float(M7_LOOKBACK_S), horizon_s=float(M7_HORIZON_S),
                window_s=float(window_s), selected_features=sel,
            )
            continue
        seq = build_sequences(df, lookback_s=float(M7_LOOKBACK_S),
                              horizon_s=float(M7_HORIZON_S),
                              window_s=float(window_s),
                              selected_features=sel)
        _sequences_by_window[int(window_s)] = seq
        print(f"window_s={window_s}: sequences X.shape={seq['X'].shape}  "
              f"y_next1min.shape={seq['y_next1min'].shape}")
'''


# ───────────────────────── 26. code-finalise ───────────────────────────
CODE_FINALISE = '''def _auto_feature_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"FE-{stamp}-*")] if base.exists() else []
    return f"FE-{stamp}-{len(existing) + 1:04d}"


def _atomic_write_text(path: Path, text: str) -> None:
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


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "plotly", "jinja2"):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs


def _build_feature_dict(features_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in features_df.columns:
        if c in AUX_COLS:
            continue
        rows.append({
            "name": c,
            "signal": _feature_signal(c),
            "family": _feature_family(c),
            "modality": feature_to_modality(c),
            "live_safe": True,
        })
    return pd.DataFrame(rows)


def run_m7(run_folder: Path, eligible: list[dict],
           features_by_window: dict[int, pd.DataFrame],
           selection_by_window: dict[int, dict],
           fusion_by_window: dict[int, dict],
           sequences_by_window: dict[int, dict],
           extract_qc: dict[str, dict],
           cfg: dict) -> dict:
    """Pure function: write every eligible user's features/FE-* overlay.

    M7 emits a single per-run feature directory but writes per-user overlays
    so M8/M10 can read user_XXX/features/FE-*/.
    """
    manifests: dict[str, dict] = {}
    t0 = datetime.now(timezone.utc)
    psd_skipped: dict[str, list[str]] = {}

    for u in eligible:
        uid = u["user_id"]
        feat_dir = u["pp_dir"].parent / "features"
        fe_id = _auto_feature_id(feat_dir)
        out_dir = feat_dir / fe_id

        # 1. Per-window parquets.
        per_window_summary = []
        for window_s, df in features_by_window.items():
            sub = df[df["uid"] == uid].copy()
            _atomic_write_df(out_dir / f"features_{window_s}s.parquet", sub, fmt="parquet")
            sel_info = selection_by_window.get(int(window_s), {})
            seq = sequences_by_window.get(int(window_s), {})
            n_sequences = int(seq.get("X").shape[0]) if seq and seq.get("X") is not None else 0
            per_window_summary.append({
                "window_s":    int(window_s),
                "n_windows":   int(len(sub)),
                "n_features":  int(max(0, sub.shape[1] - len(AUX_COLS))),
                "n_kept":      int(len(sel_info.get("kept", []))),
                "n_selected":  int(len(sel_info.get("selected", []))),
                "n_sequences": n_sequences,
            })

        # 2. Selection artefacts (per window).
        for window_s, sel in selection_by_window.items():
            mi_df = pd.DataFrame([{"feature": c, "mi": v} for c, v in sel.get("mi", {}).items()])
            rf_df = pd.DataFrame([{"feature": c, "rf": v} for c, v in sel.get("rf", {}).items()])
            imp = mi_df.merge(rf_df, on="feature", how="outer")
            imp["combined"] = imp[["mi", "rf"]].sum(axis=1, skipna=True)
            imp = imp.sort_values("combined", ascending=False)
            _atomic_write_df(out_dir / "selection" / f"importance_{window_s}s.csv", imp)

            df_w = features_by_window.get(int(window_s), pd.DataFrame())
            kept = sel.get("kept", [])
            if df_w is not None and not df_w.empty and kept:
                corr = df_w[kept].corr(method="pearson", numeric_only=True).abs()
                _atomic_write_df(
                    out_dir / "selection" / f"correlation_matrix_{window_s}s.csv",
                    corr.reset_index().rename(columns={"index": "feature"}))
            drop_df = pd.DataFrame(sel.get("dropped_redundant", []))
            _atomic_write_df(out_dir / "selection" / f"drop_redundant_{window_s}s.csv", drop_df)
            _atomic_write_text(
                out_dir / "selection" / f"selected_features_{window_s}s.json",
                json.dumps({"window_s": int(window_s),
                            "selected": list(sel.get("selected", [])),
                            "n_kept_after_corr": int(len(sel.get("kept", []))),
                            "n_dropped_redundant": int(len(sel.get("dropped_redundant", []))),
                            "train_rows_used": int(sel.get("train_rows_used", 0))},
                           indent=2))

            # feature_decisions_<W>s.csv -- one row per numeric feature with
            # {status, reason, detail, mi, rf, combined, mi_rank, rf_rank,
            #  corr_partner, abs_corr} so every accept / reject outcome is
            # traceable back to the filter that produced it.
            dec = build_feature_decisions(
                df_w if df_w is not None else pd.DataFrame(), sel,
                label_col="target_label", partition_col="partition",
                corr_threshold=float(cfg["corr_threshold"]),
                top_k=int(cfg["top_k"]),
            )
            _atomic_write_df(
                out_dir / "selection" / f"feature_decisions_{window_s}s.csv", dec)

        # 3. Fusion outputs (per window).
        for window_s, fusion in fusion_by_window.items():
            sub_fl = fusion["feature_level"]
            sub_fl = sub_fl[sub_fl["uid"] == uid] if "uid" in sub_fl.columns else sub_fl
            _atomic_write_df(out_dir / "fusion" / f"feature_level_{window_s}s.parquet",
                             sub_fl, fmt="parquet")
            for mod, blk in fusion["decision_level"].items():
                sub_dl = blk[blk["uid"] == uid] if "uid" in blk.columns else blk
                _atomic_write_df(
                    out_dir / "fusion" / f"decision_level_inputs_{window_s}s" / f"{mod}.parquet",
                    sub_dl, fmt="parquet")

        # 4. Sequences (per window).
        for window_s, seq in sequences_by_window.items():
            mask = (seq.get("uid") == uid) if seq.get("uid") is not None and seq["uid"].size else None
            if mask is not None and mask.any():
                payload = {k: (v[mask] if hasattr(v, "__getitem__") and v.size else v)
                           for k, v in seq.items()}
            else:
                payload = {k: (np.zeros((0,) + (v.shape[1:] if hasattr(v, "shape") and v.ndim > 1 else ()))
                               if hasattr(v, "shape") else np.array([], dtype=object))
                           for k, v in seq.items()}
            (out_dir / "sequence_3min").mkdir(parents=True, exist_ok=True)
            # np.savez_compressed forces an .npz suffix -- write to a sibling
            # tmp name so os.replace can atomically swap into the final slot.
            final = out_dir / "sequence_3min" / f"sequences_{window_s}s.npz"
            tmp = out_dir / "sequence_3min" / f"sequences_{window_s}s.tmp.npz"
            np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in payload.items()})
            os.replace(tmp, final)

        # 5. feature_dict.csv (use the largest window's features).
        biggest_w = max(features_by_window.keys()) if features_by_window else None
        if biggest_w is not None:
            fdict = _build_feature_dict(features_by_window[biggest_w])
            _atomic_write_df(out_dir / "feature_dict.csv", fdict)

        # 6. qc.json (per user).
        qc_payload = {
            "user_id": uid,
            "extract": extract_qc.get(uid, {}),
            "selection_summary": {
                f"window_{w}s": {
                    "n_kept": len(selection_by_window.get(int(w), {}).get("kept", [])),
                    "n_dropped_redundant": len(selection_by_window.get(int(w), {}).get("dropped_redundant", [])),
                    "n_selected": len(selection_by_window.get(int(w), {}).get("selected", [])),
                } for w in features_by_window
            },
            "psd_skipped_signals": [
                f"hrv (window_s < {int(PSD_MIN_WINDOW_S)})" for w in features_by_window if w < PSD_MIN_WINDOW_S
            ],
        }
        _atomic_write_text(out_dir / "qc.json", json.dumps(qc_payload, indent=2))
        for w in features_by_window:
            if w < PSD_MIN_WINDOW_S:
                psd_skipped.setdefault(uid, []).append(f"hrv@{w}s")

        # 7. Figures + report.
        sel_default = selection_by_window.get(biggest_w or list(features_by_window)[0], {})
        df_default = features_by_window.get(biggest_w or list(features_by_window)[0], pd.DataFrame())
        importance = {c: float(sel_default.get("mi", {}).get(c, 0.0)) +
                          float(sel_default.get("rf", {}).get(c, 0.0))
                      for c in sel_default.get("kept", [])}
        fig_imp = fig_importance_bar(importance, top_k=20,
                                      title=f"Top-20 importance ({biggest_w} s)")
        fig_save_standalone(fig_imp, out_dir / "figures" / f"importance_top20_{biggest_w}s.html")

        kept = sel_default.get("kept", [])[:40]
        if kept and not df_default.empty:
            corr = df_default[kept].corr(method="pearson", numeric_only=True).abs()
        else:
            corr = pd.DataFrame()
        fig_cor = fig_correlation_heatmap(corr, title=f"Correlation ({biggest_w} s)")
        fig_save_standalone(fig_cor, out_dir / "figures" / f"correlation_heatmap_{biggest_w}s.html")

        fig_eda = fig_feature_distribution(df_default[df_default["uid"] == uid] if "uid" in df_default.columns else df_default, "eda_")
        fig_save_standalone(fig_eda, out_dir / "figures" / "feature_dist_EDA.html")
        fig_hrv = fig_feature_distribution(df_default[df_default["uid"] == uid] if "uid" in df_default.columns else df_default, "hrv_")
        fig_save_standalone(fig_hrv, out_dir / "figures" / "feature_dist_HRV.html")

        seq_default = sequences_by_window.get(biggest_w or list(features_by_window)[0], {})
        if seq_default and seq_default.get("uid") is not None and seq_default["uid"].size:
            mask = seq_default["uid"] == uid
            if mask.any():
                fig_seq = fig_sequence_demo(seq_default["X"][mask], seq_default["y_next1min"][mask], uid)
            else:
                fig_seq = fig_sequence_demo(np.zeros((0, 1, 1)), np.zeros((0, 13)), uid)
        else:
            fig_seq = fig_sequence_demo(np.zeros((0, 1, 1)), np.zeros((0, 13)), uid)
        fig_save_standalone(fig_seq, out_dir / "figures" / f"sequence_demo_{uid}.html")

        report_html = render_feature_report(
            run_id=run_folder.name, feature_id=fe_id, n_users=len(eligible),
            windows=per_window_summary,
            default_window_s=int(biggest_w or list(features_by_window)[0]),
            fig_importance=fig_to_div(fig_imp),
            fig_corr=fig_to_div(fig_cor),
            fig_eda_dist=fig_to_div(fig_eda),
            fig_hrv_dist=fig_to_div(fig_hrv),
            fig_seq_html=fig_to_div(fig_seq),
        )
        _atomic_write_text(out_dir / "feature_report.html", report_html)

        # 8. manifest.json (last - signals success).
        manifest = {
            "source_tag": M7_SOURCE_TAG,
            "feature_id": fe_id,
            "source_run": run_folder.name,
            "source_pp_id": u["metadata"].get("preprocessing_id"),
            "user_id": uid,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": int(cfg["seed"]),
            "windows": per_window_summary,
            "lookback_s": float(cfg["lookback_s"]),
            "horizon_s":  float(cfg["horizon_s"]),
            "stride_s":   float(cfg["stride_s"]),
            "eda_decomposition": cfg["eda_method"],
            "selection_split_source": cfg["partition_source"],
            "psd_skipped_signals": psd_skipped.get(uid, []),
            "config": {
                "corr_threshold": float(cfg["corr_threshold"]),
                "top_k": int(cfg["top_k"]),
                "rf_n_estimators": DEFAULT_RF_N_ESTIMATORS,
                "psd_min_window_s": PSD_MIN_WINDOW_S,
            },
            "packages": _packages_snapshot(),
            "elapsed_s": (datetime.now(timezone.utc) - t0).total_seconds(),
        }
        _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2))
        manifests[uid] = manifest

    return manifests


_m7_save_report: dict | None = None

def _do_save_m7(_=None):
    global _m7_save_report
    if M7_SKIPPED:
        print("(skipped)")
        return
    cfg = {
        "seed": int(M7_SEED),
        "stride_s": float(M7_STRIDE_S),
        "lookback_s": float(M7_LOOKBACK_S),
        "horizon_s": float(M7_HORIZON_S),
        "eda_method": str(M7_EDA_METHOD),
        "corr_threshold": float(M7_CORR_THRESHOLD),
        "top_k": int(M7_TOP_K),
        "partition_source": partition_source,
    }
    _m7_save_report = run_m7(run_folder, eligible, _features_by_window,
                             _selection_by_window, _fusion_by_window,
                             _sequences_by_window, _extract_qc, cfg)
    print(f"wrote features/FE-* for {len(_m7_save_report)} user(s)")


import sys
if not M7_SKIPPED:
    if sys.stdout.isatty() or globals().get("M7_MODE") == "skip":
        save_btn = widgets.Button(description="Save M7 features", button_style="primary",
                                   icon="floppy-o")
        save_out = widgets.Output()

        def _on_save(_):
            with save_out:
                clear_output()
                _do_save_m7()

        save_btn.on_click(_on_save)
        display(save_btn, save_out)
    else:
        # Headless fallback - auto-save.
        _do_save_m7()
        print(f"headless fallback wrote features/FE-* for {len(_m7_save_report or {})} user(s)")
'''


# ──────────────────────────── 27. code-verify ──────────────────────────
CODE_VERIFY = '''if M7_SKIPPED or _m7_save_report is None:
    print("(code-verify skipped - M7 not running.)")
else:
    checks = []
    for uid, manifest in _m7_save_report.items():
        feat_root = run_folder / uid / "features" / manifest["feature_id"]
        # 1. Required files per window.
        for w in M7_WINDOWS:
            for rel in (f"features_{w}s.parquet",
                         f"selection/selected_features_{w}s.json",
                         f"selection/importance_{w}s.csv",
                         f"selection/feature_decisions_{w}s.csv",
                         f"fusion/feature_level_{w}s.parquet",
                         f"sequence_3min/sequences_{w}s.npz"):
                p = feat_root / rel
                assert p.exists(), f"missing: {p}"
                assert p.stat().st_size > 0, f"empty: {p}"
        for rel in ("manifest.json", "qc.json", "feature_dict.csv", "feature_report.html"):
            p = feat_root / rel
            assert p.exists(), f"missing: {p}"
            assert p.stat().st_size > 0, f"empty: {p}"

        # 2. Manifest shape.
        disk_manifest = json.loads((feat_root / "manifest.json").read_text())
        assert disk_manifest["source_tag"] == M7_SOURCE_TAG, disk_manifest

        # 3. Sequence shape sanity.
        for w in M7_WINDOWS:
            with np.load(feat_root / "sequence_3min" / f"sequences_{w}s.npz", allow_pickle=True) as z:
                expected_lookback = int(round(M7_LOOKBACK_S / w))
                if z["X"].shape[0] > 0:
                    assert z["X"].shape[1] == expected_lookback, (uid, w, z["X"].shape)
                assert z["y_next1min"].shape[1] == 13, (uid, w, z["y_next1min"].shape)

        # 4. Report > 20 KB.
        rh = feat_root / "feature_report.html"
        assert rh.stat().st_size > 20_000, f"feature_report.html too small for {uid}"

        checks.append({
            "user_id":          uid,
            "feature_id":       disk_manifest["feature_id"],
            "n_windows_in_15s": next((w["n_windows"] for w in disk_manifest["windows"] if w["window_s"] == 15), 0),
            "n_windows_in_30s": next((w["n_windows"] for w in disk_manifest["windows"] if w["window_s"] == 30), 0),
            "report_kb":        rh.stat().st_size // 1024,
        })

    display(pd.DataFrame(checks))
    print("\\nALL M7 DISK CHECKS PASSED")
'''


# ──────────────────────────── Build the notebook ───────────────────────
def build() -> None:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(MD_INTRO,                      id="md-intro"),
        new_code_cell(CODE_SETUP,                        id="code-setup"),
        new_markdown_cell(MD_DESIGN,                     id="md-design"),
        new_code_cell(CODE_HELPERS_FEATURES_EDA,         id="code-helpers-features-eda"),
        new_code_cell(CODE_HELPERS_FEATURES_HR,          id="code-helpers-features-hr"),
        new_code_cell(CODE_HELPERS_FEATURES_ST_ACC_RR,   id="code-helpers-features-st-acc-rr"),
        new_code_cell(CODE_HELPERS_FEATURES_CROSS,       id="code-helpers-features-cross"),
        new_code_cell(CODE_HELPERS_WINDOWING,            id="code-helpers-windowing"),
        new_code_cell(CODE_HELPERS_AGGREGATE,            id="code-helpers-aggregate"),
        new_code_cell(CODE_HELPERS_SELECTION,            id="code-helpers-selection"),
        new_code_cell(CODE_HELPERS_SEQUENCE,             id="code-helpers-sequence"),
        new_code_cell(CODE_HELPERS_FUSION,               id="code-helpers-fusion"),
        new_code_cell(CODE_HELPERS_VIZ,                  id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_REPORT,               id="code-helpers-report"),
        new_markdown_cell(MD_MENU,                       id="md-menu"),
        new_code_cell(CODE_MENU,                         id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,                id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,                         id="code-load"),
        new_markdown_cell(MD_ELIGIBILITY,                id="md-eligibility"),
        new_code_cell(CODE_ELIGIBILITY,                  id="code-eligibility"),
        new_markdown_cell(MD_EXTRACT,                    id="md-extract"),
        new_code_cell(CODE_EXTRACT,                      id="code-extract"),
        new_code_cell(CODE_SELECT,                       id="code-select"),
        new_code_cell(CODE_FUSION,                       id="code-fusion"),
        new_code_cell(CODE_SEQUENCE,                     id="code-sequence"),
        new_code_cell(CODE_FINALISE,                     id="code-finalise"),
        new_code_cell(CODE_VERIFY,                       id="code-verify"),
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    NB_PATH.write_text(nbformat.writes(nb), encoding="utf-8")
    print(f"wrote {NB_PATH}  ({len(nb.cells)} cells)")


if __name__ == "__main__":
    build()
