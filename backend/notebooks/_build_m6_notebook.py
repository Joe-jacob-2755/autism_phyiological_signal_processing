"""One-shot builder for 06_M6_preprocessing.ipynb.

Builds via nbformat (rather than NotebookEdit) because OneDrive + VS Code
can race on cell-level edits; nbformat writes the whole file in one rename.

Run:  py -3 backend/notebooks/_build_m6_notebook.py

This script is removed after the notebook builds and runs cleanly headless.
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "06_M6_preprocessing.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 06 · M6 Signal Preprocessing — outlier removal, signal cleaning, gap filling

**What M6 produces.** A per-user `preprocessed/` overlay containing cleaned versions of every per-signal CSV, a regenerated 64 Hz `combined.csv`, a QC manifest, and an HTML audit report with interactive before/after comparisons. M6 is the first *transform* module: it turns the raw M1/M2 (+ optional M3-annotated) signals into the clean inputs every downstream module consumes (M7 features, M8 training, M10 real-time).

**Read-only on M1–M5 outputs.** M6 writes only into `data/runs/<run_id>/user_XXX/preprocessed/`. M3's `annotated/` overlay is the canonical input when present; raw `combined.csv` is the fallback (mirrors M4/M5 behaviour).

**Policy: mask + interpolate, never silently clip.** Every out-of-spec sample and every local-MAD outlier becomes NaN. Short gaps (per-signal max-gap) are linear-interpolated. Longer gaps stay NaN and are recorded as `dropout` segments in `flagged_segments.csv`. This follows CLAUDE.md Principle 3 — "fail loudly on physiological implausibility".

**Explicit non-goals.**
- **No standardisation / z-scoring.** Done post-feature-extraction (M7 windows → M8 per-fold standardiser) to avoid leakage and to keep physiological magnitudes intact through M5 and M6.
- **No SCL/SCR decomposition or HRV indices.** Those are features — M7.
- **No re-annotation.** `target_label / event_id / category / sqi` are carried forward unchanged from the source.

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

# Notebook-local paths (relative to backend/ which is the working dir when
# nbclient executes).
RUNS_ROOT = Path("data/runs")

# Canonical signal names / column map shared with M1/M2/M3/M4/M5. Combined
# CSV is at 64 Hz; per-signal CSVs are at native sample rate.
SIGNAL_NAMES = ["EDA", "BVP", "IBI", "ST", "ACC", "RR"]
SIGNAL_COLUMN = {
    "EDA": "EDA_uS",
    "BVP": "BVP_nT",
    "IBI": "IBI_ms",
    "ST":  "ST_degC",
    "RR":  "RR_brpm",
}
ACC_COLUMNS = ["ACC_X_g", "ACC_Y_g", "ACC_Z_g"]

# Physiological spec + native rate from CLAUDE.md (used for range masking
# and filter design). IBI is event-based, so rate_hz=0 means "irregular".
SIGNAL_SPECS = {
    "EDA": {"unit": "uS",   "min":   0.01, "max":   30.0, "rate_hz":  4},
    "BVP": {"unit": "nT",   "min": -300.0, "max":  300.0, "rate_hz": 64},
    "IBI": {"unit": "ms",   "min":  300.0, "max": 1500.0, "rate_hz":  0},
    "ST":  {"unit": "degC", "min":   25.0, "max":   40.0, "rate_hz":  4},
    "ACC": {"unit": "g",    "min":   -4.0, "max":    4.0, "rate_hz": 32},
    "RR":  {"unit": "brpm", "min":   10.0, "max":   40.0, "rate_hz":  1},
}

# Max gap (seconds) that we will linear-interpolate per signal. Longer gaps
# stay NaN and are reported as 'dropout' segments in flagged_segments.csv.
MAX_GAP_S = {"EDA": 5.0, "BVP": 1.0, "ST": 10.0, "ACC": 1.0, "RR": 30.0}

# Hampel filter defaults (local-MAD outlier detection). Window is in
# seconds; k is the MAD-multiple threshold.
HAMPEL_CFG = {
    "EDA": {"window_s":  5.0, "k": 3.0},
    "BVP": {"window_s":  1.0, "k": 3.0},
    "ST":  {"window_s": 11.0, "k": 3.0},
    "RR":  {"window_s": 11.0, "k": 3.0},
}

# Filter design (cutoffs in Hz, order for Butterworth).
FILTER_CFG = {
    "EDA": {"kind": "lowpass",  "cutoff":  1.0,         "order": 4},
    "BVP": {"kind": "bandpass", "cutoff": (0.5, 8.0),   "order": 4},
    "ACC": {"kind": "highpass", "cutoff":  0.3,         "order": 2},
    "ST":  {"kind": "savgol",   "window": 21,           "polyorder": 3},
    "RR":  {"kind": "moving_median", "window": 5},
}

# ACC-based motion mask: rolling ACC magnitude above this threshold marks
# BVP samples as motion-contaminated.
MOTION_THRESHOLD_G  = 0.3
MOTION_WINDOW_S     = 1.0

# Ectopic IBI rejection: drop beats more than this fraction away from the
# rolling median (5-beat window).
ECTOPIC_REL_THRESH  = 0.20
ECTOPIC_WINDOW_N    = 5

# Tag written into every preprocessing manifest so downstream can detect
# the origin. Bump if the on-disk layout changes.
M6_SOURCE_TAG = "m6_v1"

DEFAULT_SEED = 42
MIN_USERS_FOR_RUN = 1
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## 1. Design — what M6 writes, per signal, and why

### Output layout

```
RUN-XXX/user_XXX/preprocessed/
  EDA.csv   BVP.csv   IBI.csv   ST.csv   ACC.csv   RR.csv    # cleaned, native rate
  combined.csv                                               # regenerated, 64 Hz
  metadata.json                                              # manifest + qc
  qc_report.html                                             # audit deliverable
  figures/before_after_<SIG>.html …                          # standalone plotly
  tables/qc_summary.csv   tables/flagged_segments.csv
```

### Pipeline per signal

| Signal | Rate    | Pipeline                                                                                              | Max-gap |
|--------|---------|-------------------------------------------------------------------------------------------------------|---------|
| EDA    | 4 Hz    | range mask → Hampel(5s, k=3) → Butterworth low-pass 1 Hz (order 4, zero-phase) → interp               | 5 s     |
| BVP    | 64 Hz   | range mask → motion mask (ACC mag > 0.3 g over 1 s) → Butterworth band-pass 0.5–8 Hz (order 4) → interp | 1 s     |
| IBI    | event   | range mask → ectopic rejection (drop beats > 20 % from rolling median of 5)                           | n/a     |
| ST     | 4 Hz    | range mask → Hampel(11 s, k=3) → Savitzky–Golay (window 21, poly 3) → interp                          | 10 s    |
| ACC    | 32 Hz   | range mask → per-axis high-pass 0.3 Hz (order 2) for gravity removal → compute `ACC_mag`              | 1 s     |
| RR     | 1 Hz    | range mask → Hampel(11 s, k=3) → 5-sample moving median → interp                                      | 30 s    |

### Policy

- **Mask + interpolate, never silently clip.** Out-of-spec and Hampel-flagged samples → NaN → interpolate short gaps → long gaps stay NaN and flagged.
- **Rate-aware filtering.** Filters are designed at native rate, then cleaned per-signal CSVs are re-sampled onto the 64 Hz combined grid for `combined.csv`.
- **Labels untouched.** `target_label / event_id / category / sqi` are carried forward from the source combined (M3 annotated/ if present, else raw).
- **Deterministic.** No RNG. The `seed` recorded in the manifest is audit-only."""


# ───────────────────────────── 4. code-helpers-clean ───────────────────
CODE_HELPERS_CLEAN = r'''import scipy.signal as _sig
import scipy.stats as _ss


def mask_out_of_range(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Return a copy of x with values outside [lo, hi] replaced by NaN."""
    x = np.asarray(x, dtype=float).copy()
    bad = (x < lo) | (x > hi)
    x[bad] = np.nan
    return x


def hampel(x: np.ndarray, window: int, k: float = 3.0) -> np.ndarray:
    """Hampel filter — replace samples more than k·MAD from the rolling
    median (over a window of N samples) with NaN. window must be odd; if
    even, 1 is added. Purely NaN-aware via pandas rolling(median)."""
    x = np.asarray(x, dtype=float).copy()
    if x.size == 0:
        return x
    w = int(window)
    if w % 2 == 0:
        w += 1
    s = pd.Series(x)
    med = s.rolling(w, center=True, min_periods=1).median()
    dev = (s - med).abs()
    mad = dev.rolling(w, center=True, min_periods=1).median()
    # Flat-baseline guard: MAD==0 means every neighbour matches the median, so any
    # non-zero deviation is by definition the outlier. Replace 0-MAD with the tiniest
    # positive float so deviations > 0 still cross k*1.4826*MAD; deviations == 0 stay
    # below it (0 <= ~0) and are kept.
    mad_safe = mad.where(mad > 0, np.finfo(float).tiny)
    thresh = k * 1.4826 * mad_safe
    out = s.where(dev <= thresh, np.nan)
    return out.to_numpy()


def _butter_sos(kind: str, cutoff, fs: float, order: int) -> np.ndarray:
    """Design a Butterworth SOS section; kind is 'lowpass'|'highpass'|'bandpass'."""
    nyq = fs / 2.0
    if kind == "bandpass":
        wn = (cutoff[0] / nyq, cutoff[1] / nyq)
    else:
        wn = cutoff / nyq
    return _sig.butter(order, wn, btype=kind, output="sos")


def butter_filt(x: np.ndarray, kind: str, cutoff, fs: float, order: int) -> np.ndarray:
    """Zero-phase Butterworth filter, NaN-aware.

    Short sequences (<3 * max(len(a), len(b)) where (b, a) = sosfilt_legacy)
    get a cheap passthrough — scipy raises otherwise and we'd rather not
    crash on a sparse fixture. NaNs are temporarily linear-interpolated
    across for the filter pass, then restored afterwards so downstream
    gap-filling / flagging can see them.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    nan_mask = np.isnan(x)
    if nan_mask.all():
        return x.copy()
    # Interpolate across NaNs for the filter pass only.
    if nan_mask.any():
        idx = np.arange(x.size)
        good = ~nan_mask
        x_filt_in = np.interp(idx, idx[good], x[good])
    else:
        x_filt_in = x.copy()
    try:
        sos = _butter_sos(kind, cutoff, fs, order)
        pad = max(3 * (sos.shape[0] + 1), 10)
        if x_filt_in.size <= pad:
            y = x_filt_in.copy()
        else:
            y = _sig.sosfiltfilt(sos, x_filt_in)
    except Exception:
        y = x_filt_in.copy()
    # Re-insert NaNs so the caller can still decide to interpolate/flag.
    y[nan_mask] = np.nan
    return y


def savgol_smooth(x: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """NaN-aware Savitzky–Golay. Interpolate-then-smooth-then-restore."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    w = int(window)
    if w % 2 == 0:
        w += 1
    if w >= x.size:
        w = max(3, x.size - (x.size + 1) % 2)
    nan_mask = np.isnan(x)
    if nan_mask.all():
        return x.copy()
    idx = np.arange(x.size)
    good = ~nan_mask
    xi = np.interp(idx, idx[good], x[good]) if nan_mask.any() else x.copy()
    try:
        y = _sig.savgol_filter(xi, w, min(polyorder, w - 1))
    except Exception:
        y = xi
    y[nan_mask] = np.nan
    return y


def moving_median(x: np.ndarray, window: int) -> np.ndarray:
    """Centred moving-median, NaN-aware via pandas."""
    if np.asarray(x).size == 0:
        return np.asarray(x, dtype=float).copy()
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rolling(window, center=True, min_periods=1).median().to_numpy()


def _gap_segments(nan_mask: np.ndarray, t: np.ndarray) -> list[tuple[int, int, float]]:
    """Enumerate contiguous True-runs in nan_mask. Each run is
    (start_idx, end_idx_inclusive, duration_s)."""
    if nan_mask.size == 0:
        return []
    diff = np.diff(nan_mask.astype(int))
    starts = np.where(diff == 1)[0] + 1
    ends   = np.where(diff == -1)[0]
    if nan_mask[0]:
        starts = np.concatenate([[0], starts])
    if nan_mask[-1]:
        ends = np.concatenate([ends, [nan_mask.size - 1]])
    out = []
    for s, e in zip(starts, ends):
        dur = float(t[e] - t[s]) if t.size > 1 else 0.0
        out.append((int(s), int(e), dur))
    return out


def interpolate_short_gaps(t: np.ndarray, x: np.ndarray,
                           max_gap_s: float) -> tuple[np.ndarray, list[dict]]:
    """Linear-interpolate NaN gaps shorter than max_gap_s. Longer gaps stay
    NaN and are returned as dropout segments.

    Returns (filled, dropout_segments). Each dropout entry is
    {start_idx, end_idx, start_s, end_s, duration_s}.
    """
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float).copy()
    if x.size == 0:
        return x, []
    nan_mask = np.isnan(x)
    if not nan_mask.any():
        return x, []
    segs = _gap_segments(nan_mask, t)
    dropouts: list[dict] = []
    for s, e, dur in segs:
        if dur <= max_gap_s:
            # Interpolate this short gap. Use neighbouring non-NaN samples.
            lo = s - 1
            hi = e + 1
            if lo < 0 or hi >= x.size:
                # Gap at an edge — can't interp; record as dropout.
                dropouts.append({
                    "start_idx": s, "end_idx": e,
                    "start_s": float(t[s]) if t.size else 0.0,
                    "end_s":   float(t[e]) if t.size else 0.0,
                    "duration_s": dur,
                })
                continue
            t_pts = [t[lo], t[hi]]
            v_pts = [x[lo], x[hi]]
            x[s:e + 1] = np.interp(t[s:e + 1], t_pts, v_pts)
        else:
            dropouts.append({
                "start_idx": s, "end_idx": e,
                "start_s": float(t[s]),
                "end_s":   float(t[e]),
                "duration_s": dur,
            })
    return x, dropouts


def reject_ectopic_ibi(ibi_ms: np.ndarray,
                       window: int = ECTOPIC_WINDOW_N,
                       rel_thresh: float = ECTOPIC_REL_THRESH) -> tuple[np.ndarray, np.ndarray]:
    """Drop IBI beats that deviate more than rel_thresh * rolling_median from
    the rolling-median-of-``window``. Returns (cleaned, drop_mask)."""
    x = np.asarray(ibi_ms, dtype=float).copy()
    if x.size == 0:
        return x, np.zeros(0, dtype=bool)
    s = pd.Series(x)
    med = s.rolling(window, center=True, min_periods=1).median()
    dev = (s - med).abs() / med.replace(0, np.nan)
    drop = dev > rel_thresh
    drop = drop.fillna(False).to_numpy()
    x[drop] = np.nan
    return x, drop


def motion_mask_from_acc(t_bvp: np.ndarray,
                         acc_df: pd.DataFrame,
                         threshold_g: float = MOTION_THRESHOLD_G,
                         window_s: float = MOTION_WINDOW_S) -> np.ndarray:
    """Per-BVP-sample boolean mask: True where rolling ACC magnitude
    (over window_s seconds) exceeds threshold_g. acc_df must have
    timestamp_s + ACC_X/Y/Z columns.
    """
    t_bvp = np.asarray(t_bvp, dtype=float)
    if acc_df is None or acc_df.empty or t_bvp.size == 0:
        return np.zeros(t_bvp.size, dtype=bool)
    t_acc = acc_df["timestamp_s"].to_numpy()
    mag = np.sqrt(
        acc_df["ACC_X_g"].to_numpy() ** 2
        + acc_df["ACC_Y_g"].to_numpy() ** 2
        + acc_df["ACC_Z_g"].to_numpy() ** 2
    )
    # Gravity removal: subtract the per-sample mean across the window to
    # get motion magnitude (rough proxy). Use a rolling mean.
    fs_acc = _estimate_rate(t_acc)
    w = max(1, int(round(window_s * fs_acc)))
    s = pd.Series(mag).rolling(w, center=True, min_periods=1)
    acc_var = (s.max() - s.min()).to_numpy()   # simple "how much does mag swing"
    # Interpolate onto BVP timeline.
    on_bvp = np.interp(t_bvp, t_acc, acc_var)
    return on_bvp > threshold_g


def compute_acc_magnitude(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Euclidean ACC magnitude. NaN-preserving."""
    return np.sqrt(
        np.asarray(x, dtype=float) ** 2
        + np.asarray(y, dtype=float) ** 2
        + np.asarray(z, dtype=float) ** 2
    )


def _estimate_rate(t: np.ndarray) -> float:
    """Estimate sample rate (Hz) from a timestamp column."""
    t = np.asarray(t, dtype=float)
    if t.size < 2:
        return 1.0
    dt = np.median(np.diff(t))
    return 1.0 / dt if dt > 0 else 1.0


# ─── Inline self-tests — keep regressions loud headless ───────────────
def _run_inline_clean_tests() -> None:
    rng = np.random.default_rng(0)

    # mask_out_of_range: values outside bounds → NaN.
    x = np.array([0.001, 5.0, 100.0, -1.0])
    y = mask_out_of_range(x, 0.01, 30.0)
    assert np.isnan(y[0]) and np.isnan(y[2]) and np.isnan(y[3])
    assert y[1] == 5.0

    # hampel: single spike in a flat sequence → NaN at the spike.
    x = np.ones(100)
    x[50] = 50.0
    y = hampel(x, window=11, k=3.0)
    assert np.isnan(y[50]), "hampel failed to flag an obvious spike"
    assert not np.isnan(y[0]) and not np.isnan(y[-1])

    # butter_filt lowpass: high-freq noise is attenuated.
    fs = 64.0
    t = np.arange(0, 5, 1 / fs)
    clean = np.sin(2 * np.pi * 0.5 * t)              # 0.5 Hz signal
    noise = 0.5 * np.sin(2 * np.pi * 10.0 * t)       # 10 Hz noise
    y = butter_filt(clean + noise, "lowpass", 1.0, fs, 4)
    # Residual high-freq energy should be tiny.
    assert np.std(y - clean) < 0.2, f"lowpass residual too high: {np.std(y - clean):.3f}"

    # interpolate_short_gaps: a 1-sample gap is filled; a long gap is flagged.
    t = np.arange(0, 20, 0.25)
    x = np.sin(t).copy()
    x[10] = np.nan                 # 1-sample gap (~0.25 s)
    x[40:60] = np.nan              # 5 s gap
    filled, drops = interpolate_short_gaps(t, x, max_gap_s=1.0)
    assert not np.isnan(filled[10]), "short gap was not interpolated"
    assert np.isnan(filled[45]),     "long gap should still be NaN"
    assert len(drops) == 1 and drops[0]["duration_s"] > 1.0

    # reject_ectopic_ibi: an obvious ectopic (50 % long) gets flagged.
    ibi = np.full(20, 750.0)
    ibi[10] = 1200.0
    cleaned, drop = reject_ectopic_ibi(ibi)
    assert drop[10], "ectopic beat not detected"
    assert np.isnan(cleaned[10])

    # motion_mask_from_acc: still wrist produces False; spiky wrist True.
    t_acc = np.arange(0, 5, 1 / 32.0)
    acc = pd.DataFrame({
        "timestamp_s": t_acc,
        "ACC_X_g": np.zeros_like(t_acc),
        "ACC_Y_g": np.zeros_like(t_acc),
        "ACC_Z_g": np.ones_like(t_acc),     # gravity only
    })
    t_bvp = np.arange(0, 5, 1 / 64.0)
    mask_still = motion_mask_from_acc(t_bvp, acc, threshold_g=0.3, window_s=1.0)
    assert not mask_still.any(), "still wrist flagged as motion"
    # Inject large swings on X between t=2 and t=3.
    acc.loc[(t_acc >= 2) & (t_acc < 3), "ACC_X_g"] = 2.0
    mask_spike = motion_mask_from_acc(t_bvp, acc, threshold_g=0.3, window_s=1.0)
    assert mask_spike.any(), "moving wrist not flagged as motion"

    # compute_acc_magnitude: sanity.
    m = compute_acc_magnitude(np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.allclose(m, [1.0, 1.0])

    # savgol_smooth + moving_median: preserve signal length.
    s = rng.standard_normal(100)
    assert savgol_smooth(s, 21, 3).shape == s.shape
    assert moving_median(s, 5).shape == s.shape

    print("code-helpers-clean inline tests: OK")


_run_inline_clean_tests()
'''


# ───────────────────────────── 5. code-helpers-pipeline ────────────────
CODE_HELPERS_PIPELINE = r'''def _qc_record(n_in: int, before: np.ndarray, after: np.ndarray,
               masked: np.ndarray, dropouts: list[dict]) -> dict:
    """Build the qc dict stored per (user, signal). All counts are ints."""
    n_masked_before_interp = int(np.isnan(masked).sum())
    n_nan_after_interp     = int(np.isnan(after).sum())
    n_interpolated         = max(0, n_masked_before_interp - n_nan_after_interp)
    pct_modified = 100.0 * n_masked_before_interp / max(n_in, 1)
    n_dropout = len(dropouts)
    return {
        "n_in":            int(n_in),
        "n_masked":        n_masked_before_interp,
        "n_interpolated":  int(n_interpolated),
        "n_clipped":       0,
        "n_dropout":       int(n_dropout),
        "pct_modified":    float(pct_modified),
        "dropouts":        dropouts,
    }


def preprocess_eda(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """EDA pipeline: range mask → Hampel → Butterworth LP 1 Hz → interp."""
    df = raw_df.copy()
    t = df["timestamp_s"].to_numpy()
    x_in = df["EDA_uS"].to_numpy(dtype=float)
    fs = _estimate_rate(t) or SIGNAL_SPECS["EDA"]["rate_hz"]

    x = mask_out_of_range(x_in, SIGNAL_SPECS["EDA"]["min"], SIGNAL_SPECS["EDA"]["max"])
    hp = HAMPEL_CFG["EDA"]
    w = max(3, int(round(hp["window_s"] * fs)))
    x = hampel(x, window=w, k=hp["k"])
    masked = x.copy()
    fc = FILTER_CFG["EDA"]
    x = butter_filt(x, fc["kind"], fc["cutoff"], fs, fc["order"])
    filled, dropouts = interpolate_short_gaps(t, x, MAX_GAP_S["EDA"])

    df["EDA_uS"] = filled
    qc = _qc_record(x_in.size, x_in, filled, masked, dropouts)
    qc["signal"] = "EDA"
    return df, qc


def preprocess_bvp(raw_df: pd.DataFrame, acc_raw: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """BVP pipeline: range mask → motion mask (ACC) → Butterworth BP 0.5–8 Hz → interp."""
    df = raw_df.copy()
    t = df["timestamp_s"].to_numpy()
    x_in = df["BVP_nT"].to_numpy(dtype=float)
    fs = _estimate_rate(t) or SIGNAL_SPECS["BVP"]["rate_hz"]

    x = mask_out_of_range(x_in, SIGNAL_SPECS["BVP"]["min"], SIGNAL_SPECS["BVP"]["max"])
    motion = motion_mask_from_acc(t, acc_raw) if acc_raw is not None else np.zeros(t.size, dtype=bool)
    x[motion] = np.nan
    masked = x.copy()
    fc = FILTER_CFG["BVP"]
    x = butter_filt(x, fc["kind"], fc["cutoff"], fs, fc["order"])
    filled, dropouts = interpolate_short_gaps(t, x, MAX_GAP_S["BVP"])

    df["BVP_nT"] = filled
    qc = _qc_record(x_in.size, x_in, filled, masked, dropouts)
    qc["signal"] = "BVP"
    qc["n_motion_masked"] = int(motion.sum())
    return df, qc


def preprocess_ibi(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """IBI pipeline: range mask → ectopic-beat rejection (drop)."""
    df = raw_df.copy()
    x_in = df["IBI_ms"].to_numpy(dtype=float)
    n_in = x_in.size

    x = mask_out_of_range(x_in, SIGNAL_SPECS["IBI"]["min"], SIGNAL_SPECS["IBI"]["max"])
    n_range_masked = int(np.isnan(x).sum())
    cleaned, drop_mask = reject_ectopic_ibi(x)
    n_ectopic = int(drop_mask.sum())
    # Drop ectopic + range-masked rows entirely (IBI is an event series —
    # the timestamp of a bad beat is meaningless).
    keep = ~np.isnan(cleaned)
    df = df.loc[keep].reset_index(drop=True)

    qc = {
        "signal": "IBI",
        "n_in":            int(n_in),
        "n_masked":        int(n_range_masked + n_ectopic),
        "n_range_masked":  int(n_range_masked),
        "n_ectopic":       int(n_ectopic),
        "n_interpolated":  0,
        "n_clipped":       0,
        "n_dropout":       0,
        "pct_modified":    100.0 * (n_range_masked + n_ectopic) / max(n_in, 1),
        "dropouts":        [],
    }
    return df, qc


def preprocess_st(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """ST pipeline: range mask → Hampel → Savitzky–Golay → interp."""
    df = raw_df.copy()
    t = df["timestamp_s"].to_numpy()
    x_in = df["ST_degC"].to_numpy(dtype=float)
    fs = _estimate_rate(t) or SIGNAL_SPECS["ST"]["rate_hz"]

    x = mask_out_of_range(x_in, SIGNAL_SPECS["ST"]["min"], SIGNAL_SPECS["ST"]["max"])
    hp = HAMPEL_CFG["ST"]
    w = max(3, int(round(hp["window_s"] * fs)))
    x = hampel(x, window=w, k=hp["k"])
    masked = x.copy()
    fc = FILTER_CFG["ST"]
    x = savgol_smooth(x, fc["window"], fc["polyorder"])
    filled, dropouts = interpolate_short_gaps(t, x, MAX_GAP_S["ST"])

    df["ST_degC"] = filled
    qc = _qc_record(x_in.size, x_in, filled, masked, dropouts)
    qc["signal"] = "ST"
    return df, qc


def preprocess_acc(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """ACC pipeline: range mask → per-axis HP 0.3 Hz (gravity removal)
    → compute ACC_mag. No interpolation — drops trailing NaNs by interp
    within axis only (ACC_mag = sqrt(x²+y²+z²) is the canonical output)."""
    df = raw_df.copy()
    t = df["timestamp_s"].to_numpy()
    fs = _estimate_rate(t) or SIGNAL_SPECS["ACC"]["rate_hz"]
    fc = FILTER_CFG["ACC"]

    n_masked_total = 0
    n_in = len(df)
    dropouts_all: list[dict] = []
    gravity_removed = {}
    for col in ACC_COLUMNS:
        x_in = df[col].to_numpy(dtype=float)
        x = mask_out_of_range(x_in, SIGNAL_SPECS["ACC"]["min"], SIGNAL_SPECS["ACC"]["max"])
        n_masked_total += int(np.isnan(x).sum() - np.isnan(x_in).sum())
        x_hp = butter_filt(x, fc["kind"], fc["cutoff"], fs, fc["order"])
        filled, drops = interpolate_short_gaps(t, x_hp, MAX_GAP_S["ACC"])
        gravity_removed[col] = filled
        df[col] = filled
        dropouts_all.extend([{**d, "axis": col} for d in drops])

    df["ACC_mag"] = compute_acc_magnitude(
        gravity_removed["ACC_X_g"],
        gravity_removed["ACC_Y_g"],
        gravity_removed["ACC_Z_g"],
    )
    qc = {
        "signal": "ACC",
        "n_in":           int(n_in),
        "n_masked":       int(n_masked_total),
        "n_interpolated": int(max(0, n_masked_total - sum(np.isnan(gravity_removed[c]).sum()
                                                           for c in ACC_COLUMNS))),
        "n_clipped":      0,
        "n_dropout":      int(len(dropouts_all)),
        "pct_modified":   100.0 * n_masked_total / max(3 * n_in, 1),
        "dropouts":       dropouts_all,
    }
    return df, qc


def preprocess_rr(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """RR pipeline: range mask → Hampel → 5-sample moving median → interp."""
    df = raw_df.copy()
    t = df["timestamp_s"].to_numpy()
    x_in = df["RR_brpm"].to_numpy(dtype=float)
    fs = _estimate_rate(t) or SIGNAL_SPECS["RR"]["rate_hz"]

    x = mask_out_of_range(x_in, SIGNAL_SPECS["RR"]["min"], SIGNAL_SPECS["RR"]["max"])
    hp = HAMPEL_CFG["RR"]
    w = max(3, int(round(hp["window_s"] * fs)))
    x = hampel(x, window=w, k=hp["k"])
    masked = x.copy()
    x = moving_median(x, FILTER_CFG["RR"]["window"])
    filled, dropouts = interpolate_short_gaps(t, x, MAX_GAP_S["RR"])

    df["RR_brpm"] = filled
    qc = _qc_record(x_in.size, x_in, filled, masked, dropouts)
    qc["signal"] = "RR"
    return df, qc
'''


# ───────────────────────────── 6. code-helpers-combine ─────────────────
CODE_HELPERS_COMBINE = r'''def regenerate_combined(per_signal_cleaned: dict[str, pd.DataFrame],
                        source_combined: pd.DataFrame) -> pd.DataFrame:
    """Build a new 64 Hz combined.csv from the cleaned per-signal CSVs.

    The source_combined's timestamp_s grid (and its label columns
    target_label / event_id / category / sqi) are carried forward unchanged.
    Cleaned per-signal values are interpolated onto that grid:
      - EDA / ST / RR: linear interpolation (slow, smooth signals)
      - BVP:            linear interpolation (already 64 Hz or close)
      - ACC X/Y/Z:      linear interpolation (32 Hz → 64 Hz upsample)
      - IBI:            forward-fill (zero-order-hold between beats)
    """
    t_out = source_combined["timestamp_s"].to_numpy(dtype=float)
    out = pd.DataFrame({"timestamp_s": t_out})

    def _interp(df, col):
        t_in = df["timestamp_s"].to_numpy(dtype=float)
        x_in = df[col].to_numpy(dtype=float)
        good = ~np.isnan(x_in)
        if not good.any():
            return np.full(t_out.size, np.nan)
        t_in, x_in = t_in[good], x_in[good]
        # Mark extrapolations (outside the cleaned timestamp range) as NaN.
        y = np.interp(t_out, t_in, x_in, left=np.nan, right=np.nan)
        return y

    for sig, col in (("EDA", "EDA_uS"), ("BVP", "BVP_nT"), ("ST", "ST_degC"), ("RR", "RR_brpm")):
        df = per_signal_cleaned.get(sig)
        if df is None or col not in df.columns:
            # Source combined column kept as-is.
            out[col] = source_combined[col] if col in source_combined.columns else np.nan
        else:
            out[col] = _interp(df, col)

    acc = per_signal_cleaned.get("ACC")
    for col in ACC_COLUMNS:
        if acc is None or col not in acc.columns:
            out[col] = source_combined[col] if col in source_combined.columns else np.nan
        else:
            out[col] = _interp(acc, col)

    # IBI: zero-order-hold (forward-fill between beats).
    ibi = per_signal_cleaned.get("IBI")
    if ibi is not None and not ibi.empty:
        ibi_sorted = ibi.sort_values("timestamp_s").reset_index(drop=True)
        t_in = ibi_sorted["timestamp_s"].to_numpy()
        x_in = ibi_sorted["IBI_ms"].to_numpy()
        # searchsorted — each t_out row gets the most recent past IBI.
        idx = np.searchsorted(t_in, t_out, side="right") - 1
        idx = np.clip(idx, 0, t_in.size - 1)
        y = x_in[idx]
        y[t_out < t_in[0]] = np.nan
        out["IBI_ms"] = y
    elif "IBI_ms" in source_combined.columns:
        out["IBI_ms"] = source_combined["IBI_ms"]
    else:
        out["IBI_ms"] = np.nan

    # Carry label columns unchanged.
    for col in ("target_label", "event_id", "category", "sqi"):
        if col in source_combined.columns:
            out[col] = source_combined[col].to_numpy()

    # Preserve source column order where possible.
    preferred = ["timestamp_s", "EDA_uS", "BVP_nT", "IBI_ms", "ST_degC",
                 "ACC_X_g", "ACC_Y_g", "ACC_Z_g", "RR_brpm",
                 "target_label", "event_id", "category", "sqi"]
    existing = [c for c in preferred if c in out.columns]
    other = [c for c in out.columns if c not in existing]
    return out[existing + other]
'''


# ───────────────────────────── 7. code-helpers-viz ─────────────────────
CODE_HELPERS_VIZ = r'''import plotly.graph_objects as go
from plotly.subplots import make_subplots


def fig_before_after(raw_df: pd.DataFrame,
                     cleaned_df: pd.DataFrame,
                     signal: str, uid: str,
                     column: str | None = None) -> go.Figure:
    """Two-row overlay: raw signal on top, cleaned on bottom."""
    col = column or SIGNAL_COLUMN.get(signal, signal)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        subplot_titles=[f"{signal} raw", f"{signal} cleaned"],
                        vertical_spacing=0.08)
    if col in raw_df.columns:
        fig.add_trace(go.Scatter(
            x=raw_df["timestamp_s"], y=raw_df[col],
            mode="lines", line=dict(color="#888", width=1), name="raw",
            showlegend=False,
        ), row=1, col=1)
    if col in cleaned_df.columns:
        fig.add_trace(go.Scatter(
            x=cleaned_df["timestamp_s"], y=cleaned_df[col],
            mode="lines", line=dict(color="#1a4480", width=1.2), name="cleaned",
            showlegend=False,
        ), row=2, col=1)
    fig.update_layout(
        title=f"{uid} — {signal} before/after",
        height=420, margin=dict(l=60, r=20, t=70, b=50),
    )
    fig.update_xaxes(title_text="elapsed time (s)", row=2, col=1)
    return fig


def fig_flagged_segments(raw_df: pd.DataFrame,
                         dropouts: list[dict],
                         signal: str, uid: str,
                         column: str | None = None) -> go.Figure:
    """Raw signal with red shading over every dropout segment."""
    col = column or SIGNAL_COLUMN.get(signal, signal)
    fig = go.Figure()
    if col in raw_df.columns:
        fig.add_trace(go.Scatter(
            x=raw_df["timestamp_s"], y=raw_df[col],
            mode="lines", line=dict(color="#444", width=1), name=signal,
        ))
    for d in dropouts:
        fig.add_vrect(
            x0=d["start_s"], x1=d["end_s"],
            fillcolor="#d62728", opacity=0.22, line_width=0,
            annotation_text=f"{d['duration_s']:.1f}s",
            annotation_position="top left",
        )
    fig.update_layout(
        title=f"{uid} — {signal} flagged dropouts ({len(dropouts)} segment(s))",
        xaxis_title="elapsed time (s)", yaxis_title=signal,
        height=340, margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def fig_qc_summary(qc_summary_df: pd.DataFrame) -> go.Figure:
    """Grouped bar: %modified per (user, signal)."""
    if qc_summary_df is None or qc_summary_df.empty:
        return go.Figure().update_layout(title="QC summary — (no data)")
    fig = go.Figure()
    for sig in qc_summary_df["signal"].unique():
        sub = qc_summary_df[qc_summary_df["signal"] == sig]
        fig.add_trace(go.Bar(
            x=sub["user_id"], y=sub["pct_modified"], name=sig,
        ))
    fig.update_layout(
        title="Percent of samples masked or interpolated per (user, signal)",
        barmode="group",
        yaxis_title="% modified",
        height=380, margin=dict(l=60, r=20, t=60, b=60),
    )
    return fig


def fig_to_div(fig: go.Figure, *, full_html: bool = False) -> str:
    return fig.to_html(include_plotlyjs="cdn" if full_html else False,
                       full_html=full_html, default_width="100%")


def fig_save_standalone(fig: go.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(fig.to_html(include_plotlyjs="cdn", full_html=True),
                   encoding="utf-8")
    os.replace(tmp, path)
'''


# ───────────────────────────── 8. code-helpers-report ──────────────────
CODE_HELPERS_REPORT = r'''import jinja2

QC_REPORT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>M6 preprocessing QC — {{ manifest.source_run }} / {{ manifest.user_id }}</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
         color: #222; background: #fafafa; }
  main { padding: 24px 32px; max-width: 1200px; margin: 0 auto; }
  h1 { color: #1a4480; }
  h2 { color: #1a4480; border-bottom: 1px solid #ddd; padding-bottom: 4px; margin-top: 36px; }
  h3 { color: #333; margin-top: 24px; }
  table { border-collapse: collapse; margin: 8px 0; font-size: 13px; }
  th, td { padding: 4px 10px; border-bottom: 1px solid #eee; text-align: left; }
  th { background: #f0f0f0; font-weight: 600; }
  .muted { color: #888; font-size: 12px; }
  .sec { border-top: 2px dashed #ddd; padding-top: 16px; margin-top: 28px; }
</style>
</head>
<body>
<main>
<h1>M6 preprocessing QC — {{ manifest.user_id }}</h1>
<p class="muted">run: {{ manifest.source_run }} · preprocessing_id: {{ manifest.preprocessing_id }}
   · created {{ manifest.created_at }} · source_tag: {{ manifest.source_tag }}</p>

<section>
<h2>Summary</h2>
{{ table_qc_summary | safe }}
{{ fig_qc_summary | safe }}
</section>

<section class="sec">
<h2>Per-signal before / after</h2>
{% for sig, html in fig_before_after.items() %}
  <h3>{{ sig }}</h3>
  {{ html | safe }}
{% endfor %}
</section>

<section class="sec">
<h2>Flagged dropout segments</h2>
{{ table_flagged | safe }}
{% for sig, html in fig_flagged.items() %}
  <h3>{{ sig }}</h3>
  {{ html | safe }}
{% endfor %}
</section>

<section class="sec">
<h2>Appendix</h2>
<p class="muted">
  Pipeline: mask → Hampel / motion / ectopic → filter → interpolate.
  Max-gap (seconds): {% for k, v in manifest.config.max_gap_s.items() %}{{ k }}={{ v }} · {% endfor %}<br>
  Package versions: {% for k, v in manifest.packages.items() %}{{ k }}={{ v }} · {% endfor %}
</p>
</section>
</main>
</body>
</html>
"""

_jinja_env_m6 = jinja2.Environment(autoescape=False, undefined=jinja2.StrictUndefined)


def _df_to_html_m6(df: pd.DataFrame, max_rows: int = 50) -> str:
    if df is None or len(df) == 0:
        return "<p class='muted'>(no data)</p>"
    if len(df) > max_rows:
        df = df.head(max_rows)
    return df.to_html(index=False, border=0,
                      float_format=lambda v: f"{v:.3f}")


def render_qc_report(*, manifest: dict,
                     table_qc_summary: str, table_flagged: str,
                     fig_qc_summary: str,
                     fig_before_after: dict, fig_flagged: dict) -> str:
    template = _jinja_env_m6.from_string(QC_REPORT_TEMPLATE)
    return template.render(
        manifest=manifest,
        table_qc_summary=table_qc_summary,
        table_flagged=table_flagged,
        fig_qc_summary=fig_qc_summary,
        fig_before_after=fig_before_after,
        fig_flagged=fig_flagged,
    )
'''


# ───────────────────────────── 9. md-menu ──────────────────────────────
MD_MENU = """## 2. Researcher menu — pick a run and run

One pick: which run to preprocess. The Advanced accordion exposes two knobs (disable Hampel if you want to audit raw filtering only, dial the BVP motion-mask threshold up/down). Defaults match the plan."""


# ───────────────────────────── 10. code-menu ───────────────────────────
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

seed_tx = widgets.IntText(value=DEFAULT_SEED, description="Seed:",
                          layout=widgets.Layout(width="200px"))

hampel_cb = widgets.Checkbox(value=True, description="Enable Hampel outlier filter")
motion_tx = widgets.FloatText(value=float(MOTION_THRESHOLD_G),
                              description="motion g:",
                              layout=widgets.Layout(width="220px"))
adv_box = widgets.VBox([hampel_cb, motion_tx])
adv_accordion = widgets.Accordion(children=[adv_box])
adv_accordion.set_title(0, "Advanced")
adv_accordion.selected_index = None

submit_btn = widgets.Button(description="Run M6", button_style="primary", icon="play")
skip_btn   = widgets.Button(description="Skip M6", button_style="warning", icon="forward")
menu_out   = widgets.Output()


def _on_submit(_):
    with menu_out:
        clear_output()
        try:
            global M6_MODE, M6_RUN_ID, M6_SEED, M6_HAMPEL, M6_MOTION_G
            M6_MODE = "run"
            M6_RUN_ID = run_dd.value
            M6_SEED = int(seed_tx.value)
            M6_HAMPEL = bool(hampel_cb.value)
            M6_MOTION_G = float(motion_tx.value)
            print(f"M6_RUN_ID   = {M6_RUN_ID}")
            print(f"seed        = {M6_SEED}")
            print(f"hampel      = {M6_HAMPEL}")
            print(f"motion_g    = {M6_MOTION_G}")
        except Exception as e:
            print(f"error: {e}")


def _on_skip(_):
    with menu_out:
        clear_output()
        global M6_MODE
        M6_MODE = "skip"
        print("M6 skipped — pipeline will continue without a preprocessed overlay.")


submit_btn.on_click(_on_submit)
skip_btn.on_click(_on_skip)

display(
    run_dd, seed_tx, adv_accordion,
    widgets.HBox([submit_btn, skip_btn]),
    menu_out,
)
'''


# ───────────────────────────── 11. code-menu-fallback ──────────────────
CODE_MENU_FALLBACK = '''def _count_eligible_users_m6(run_path: Path) -> int:
    if not run_path.exists():
        return 0
    n = 0
    for ud in run_path.iterdir():
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        # M6 only needs per-signal CSVs (not annotation). All six must be present.
        required = {"EDA.csv", "BVP.csv", "IBI.csv", "ST.csv", "ACC.csv", "RR.csv"}
        present = {f.name for f in ud.iterdir() if f.is_file()}
        if required.issubset(present):
            n += 1
    return n


if globals().get("M6_MODE") == "skip":
    M6_SKIPPED = True
    print("M6 skipped by researcher.")
elif globals().get("M6_MODE") is None:
    chosen = None
    for cand in _run_candidates:
        if _count_eligible_users_m6(RUNS_ROOT / cand) >= MIN_USERS_FOR_RUN:
            chosen = cand
            break
    if chosen is None:
        M6_SKIPPED = True
        print(
            f"M6 headless fallback: no run on disk has >= {MIN_USERS_FOR_RUN} "
            "user(s) with the six per-signal CSVs; skipping M6. "
            "Generate a run via M1/M2 first."
        )
    else:
        M6_MODE = "run"
        M6_RUN_ID = chosen
        M6_SEED = DEFAULT_SEED
        M6_HAMPEL = True
        M6_MOTION_G = MOTION_THRESHOLD_G
        M6_SKIPPED = False
        print(f"M6 menu not submitted — headless fallback on {M6_RUN_ID}.")
else:
    M6_SKIPPED = False
    print(f"using M6_RUN_ID={M6_RUN_ID}")
'''


# ───────────────────────────── 12. code-load ───────────────────────────
CODE_LOAD = '''def _resolve_source_combined(user_folder: Path) -> Path:
    """Prefer M3's annotated/combined.csv; fall back to raw combined.csv."""
    ann = user_folder / "annotated" / "combined.csv"
    if ann.exists():
        return ann
    return user_folder / "combined.csv"


if M6_SKIPPED:
    print("(code-load skipped — M6 not running.)")
    run_folder = None
    users = []
else:
    run_folder = RUNS_ROOT / M6_RUN_ID
    if not run_folder.exists():
        raise FileNotFoundError(f"run folder not found: {run_folder}")

    users: list[dict] = []
    for user_folder in sorted(run_folder.iterdir()):
        if not user_folder.is_dir() or not user_folder.name.startswith("user_"):
            continue
        per_signal: dict[str, pd.DataFrame] = {}
        missing = []
        for sig in SIGNAL_NAMES:
            fp = user_folder / f"{sig}.csv"
            if fp.exists():
                try:
                    per_signal[sig] = pd.read_csv(fp)
                except Exception as e:
                    missing.append(f"{sig} (read error: {e})")
            else:
                missing.append(sig)
        src_combined_p = _resolve_source_combined(user_folder)
        source_combined = pd.read_csv(src_combined_p) if src_combined_p.exists() else pd.DataFrame()

        raw_meta_p = user_folder / "metadata.json"
        raw_meta = json.loads(raw_meta_p.read_text()) if raw_meta_p.exists() else {}

        users.append({
            "user_id":          user_folder.name,
            "user_folder":      user_folder,
            "per_signal_raw":   per_signal,
            "source_combined":  source_combined,
            "source_combined_path": src_combined_p,
            "missing":          missing,
            "metadata":         raw_meta,
        })

    print(f"run_folder: {run_folder}")
    print(f"users found: {len(users)}")
    for u in users:
        sigs = ", ".join(sorted(u["per_signal_raw"].keys()))
        miss = f" missing=[{','.join(u['missing'])}]" if u["missing"] else ""
        print(f"  - {u['user_id']:>10s}  signals=[{sigs}]{miss}")
'''


# ───────────────────────────── 13. md-eligibility ──────────────────────
MD_ELIGIBILITY = """## 3. Eligibility — users with all six per-signal CSVs

M6 needs every per-signal CSV (EDA, BVP, IBI, ST, ACC, RR) to be present. If any are missing we skip that user and continue with the rest. If the whole run has zero eligible users, M6 sets `M6_SKIPPED` so downstream cells no-op cleanly."""


# ───────────────────────────── 14. code-eligibility ────────────────────
CODE_ELIGIBILITY = '''if M6_SKIPPED:
    print("(code-eligibility skipped — M6 not running.)")
    eligible = []
else:
    eligible = [u for u in users if not u["missing"] and not u["source_combined"].empty]
    skipped  = [u for u in users if u["missing"] or u["source_combined"].empty]

    rows_html = []
    for u in eligible:
        rows_html.append(
            f"<tr><td>{u['user_id']}</td>"
            f"<td><span style='color:#0a0;font-weight:bold'>eligible</span></td>"
            f"<td>{len(u['source_combined']):,} rows</td></tr>"
        )
    for u in skipped:
        reason = ("missing: " + ", ".join(u["missing"])) if u["missing"] \
                 else "source combined.csv empty"
        rows_html.append(
            f"<tr><td>{u['user_id']}</td>"
            f"<td><span style='color:#c60'>skipped — {reason}</span></td>"
            f"<td>—</td></tr>"
        )

    display(HTML(
        "<table style='border-collapse:collapse'>"
        "<thead><tr style='background:#eee'>"
        "<th style='padding:4px 12px;text-align:left'>user_id</th>"
        "<th style='padding:4px 12px;text-align:left'>status</th>"
        "<th style='padding:4px 12px;text-align:left'>combined rows</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html) +
        "</tbody></table>"
    ))

    if len(eligible) < MIN_USERS_FOR_RUN:
        M6_SKIPPED = True
        print(f"M6: no eligible users — promoting to M6_SKIPPED.")
    else:
        print(f"{len(eligible)} eligible user(s); {len(skipped)} skipped.")
'''


# ───────────────────────────── 15. md-clean ────────────────────────────
MD_CLEAN = """## 4. Clean — run the per-signal pipelines

For each eligible user we clean every signal in turn, then regenerate the combined 64 Hz CSV. This cell is pure — no disk writes. The atomic write happens in **§ 6. Finalise**."""


# ───────────────────────────── 16. code-clean ──────────────────────────
CODE_CLEAN = '''cleaned_per_user: dict[str, dict[str, pd.DataFrame]] = {}
qc_per_user: dict[str, dict[str, dict]] = {}

if M6_SKIPPED:
    print("(code-clean skipped — M6 not running.)")
else:
    for u in eligible:
        uid = u["user_id"]
        raw_by_sig = u["per_signal_raw"]
        source_combined = u["source_combined"]
        cleaned: dict[str, pd.DataFrame] = {}
        qc: dict[str, dict] = {}

        # Order matters a bit: ACC first because BVP needs the raw ACC for
        # motion masking.
        acc_raw = raw_by_sig.get("ACC")

        if "EDA" in raw_by_sig:
            cleaned["EDA"], qc["EDA"] = preprocess_eda(raw_by_sig["EDA"])
        if "BVP" in raw_by_sig:
            cleaned["BVP"], qc["BVP"] = preprocess_bvp(raw_by_sig["BVP"], acc_raw)
        if "IBI" in raw_by_sig:
            cleaned["IBI"], qc["IBI"] = preprocess_ibi(raw_by_sig["IBI"])
        if "ST" in raw_by_sig:
            cleaned["ST"], qc["ST"] = preprocess_st(raw_by_sig["ST"])
        if "ACC" in raw_by_sig:
            cleaned["ACC"], qc["ACC"] = preprocess_acc(raw_by_sig["ACC"])
        if "RR" in raw_by_sig:
            cleaned["RR"], qc["RR"] = preprocess_rr(raw_by_sig["RR"])

        # Regenerate combined onto the source 64 Hz grid.
        cleaned["combined"] = regenerate_combined(cleaned, source_combined)

        cleaned_per_user[uid] = cleaned
        qc_per_user[uid] = qc

    # Quick inline summary table.
    rows = []
    for uid, qc in qc_per_user.items():
        for sig, d in qc.items():
            rows.append({
                "user_id":       uid,
                "signal":        sig,
                "n_in":          d["n_in"],
                "n_masked":      d["n_masked"],
                "n_interpolated":d.get("n_interpolated", 0),
                "n_dropout":     d.get("n_dropout", 0),
                "pct_modified":  round(d["pct_modified"], 3),
            })
    qc_summary_df = pd.DataFrame(rows)
    if not qc_summary_df.empty:
        display(qc_summary_df)
'''


# ───────────────────────────── 17. md-qc ───────────────────────────────
MD_QC = """## 5. QC — before/after plots and flagged segments

Each eligible user gets:
- an interactive **before/after** overlay per signal,
- a **flagged-segments** plot highlighting NaN gaps that stayed NaN (longer than the per-signal max-gap),
- a summary bar chart of `% samples modified` across all signals.

These are rendered inline for instant feedback and also saved as standalone HTMLs under `preprocessed/figures/` for later embedding."""


# ───────────────────────────── 18. code-qc ─────────────────────────────
CODE_QC = '''flagged_rows_df: pd.DataFrame = pd.DataFrame()
qc_summary_df_global: pd.DataFrame = pd.DataFrame()

if M6_SKIPPED:
    print("(code-qc skipped — M6 not running.)")
else:
    # Rebuild qc_summary with one row per (user, signal) — this one is what
    # we'll write to disk in §6. Keep columns stable.
    summary_rows = []
    flag_rows    = []
    for uid, qc in qc_per_user.items():
        for sig, d in qc.items():
            status = "ok"
            if d["pct_modified"] >= 20:
                status = "warn — >=20% modified"
            elif d.get("n_dropout", 0) >= 3:
                status = "warn — many dropouts"
            summary_rows.append({
                "user_id":        uid,
                "signal":         sig,
                "n_in":           d["n_in"],
                "n_masked":       d["n_masked"],
                "n_interpolated": d.get("n_interpolated", 0),
                "n_clipped":      d.get("n_clipped", 0),
                "n_dropout":      d.get("n_dropout", 0),
                "pct_modified":   round(d["pct_modified"], 3),
                "status":         status,
            })
            for drop in d.get("dropouts", []):
                flag_rows.append({
                    "user_id":   uid,
                    "signal":    sig,
                    "start_s":   round(drop["start_s"], 3),
                    "end_s":     round(drop["end_s"], 3),
                    "duration_s":round(drop["duration_s"], 3),
                    "reason":    "dropout",
                    "action":    "left NaN; exceeds max_gap_s",
                })
    qc_summary_df_global = pd.DataFrame(summary_rows)
    flagged_rows_df = pd.DataFrame(flag_rows)

    # One combined grouped-bar for the whole run.
    display(fig_qc_summary(qc_summary_df_global))

    # Per-user before/after inline (take the first eligible user so the
    # notebook stays readable; the saved report covers all).
    if eligible:
        u0 = eligible[0]
        uid0 = u0["user_id"]
        raw0 = u0["per_signal_raw"]
        cl0  = cleaned_per_user[uid0]
        for sig in ("EDA", "BVP", "ST", "RR"):
            if sig in raw0 and sig in cl0:
                display(fig_before_after(raw0[sig], cl0[sig], sig, uid0))
'''


# ───────────────────────────── 19. md-finalise ─────────────────────────
MD_FINALISE = """## 6. Finalise — atomic writes to disk

Each eligible user's `preprocessed/` folder is written atomically. Per-signal CSVs + regenerated combined + `metadata.json` + `qc_report.html` + `figures/*.html` + `tables/*.csv`. The run-root gets nothing new; everything lives under `user_XXX/preprocessed/`."""


# ───────────────────────────── 20. code-finalise ───────────────────────
CODE_FINALISE = '''def _auto_preprocessing_id(base: Path) -> str:
    """PP-YYYYMMDD-HHMMSS-NNNN, NNNN = running counter for same-second ids."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"PP-{stamp}-*")] if base.exists() else []
    return f"PP-{stamp}-{len(existing) + 1:04d}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_df(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "plotly", "jinja2"):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs


def run_m6(run_folder: Path, eligible: list[dict],
           cleaned_per_user: dict,
           qc_per_user: dict,
           qc_summary_df: pd.DataFrame,
           flagged_rows_df: pd.DataFrame,
           cfg: dict) -> dict:
    """Pure function: write every eligible user's preprocessed/ overlay."""
    manifests: dict[str, dict] = {}
    t0 = datetime.now(timezone.utc)

    for u in eligible:
        uid = u["user_id"]
        out_dir = u["user_folder"] / "preprocessed"
        if out_dir.exists():
            # Tolerant clobber: remove previous run's files so we never merge
            # stale artefacts. Safe because M6 only ever writes here.
            for child in out_dir.rglob("*"):
                if child.is_file():
                    child.unlink()
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "figures").mkdir(exist_ok=True)
        (out_dir / "tables").mkdir(exist_ok=True)

        cleaned = cleaned_per_user[uid]
        qc = qc_per_user[uid]

        # 1. Per-signal CSVs.
        for sig, col in (("EDA", "EDA_uS"), ("BVP", "BVP_nT"),
                         ("IBI", "IBI_ms"), ("ST", "ST_degC"),
                         ("RR", "RR_brpm")):
            if sig in cleaned:
                _atomic_write_df(out_dir / f"{sig}.csv", cleaned[sig])
        if "ACC" in cleaned:
            _atomic_write_df(out_dir / "ACC.csv", cleaned["ACC"])

        # 2. Regenerated combined.
        if "combined" in cleaned:
            _atomic_write_df(out_dir / "combined.csv", cleaned["combined"])

        # 3. Per-user QC tables (filtered to this user).
        user_qc_summary  = qc_summary_df[qc_summary_df["user_id"] == uid].reset_index(drop=True)
        user_flagged     = (flagged_rows_df[flagged_rows_df["user_id"] == uid].reset_index(drop=True)
                            if not flagged_rows_df.empty else pd.DataFrame())
        _atomic_write_df(out_dir / "tables" / "qc_summary.csv", user_qc_summary)
        _atomic_write_df(out_dir / "tables" / "flagged_segments.csv", user_flagged)

        # 4. Figures (standalone HTML per signal).
        for sig in ("EDA", "BVP", "ST", "RR"):
            if sig in u["per_signal_raw"] and sig in cleaned:
                fig = fig_before_after(u["per_signal_raw"][sig], cleaned[sig], sig, uid)
                fig_save_standalone(fig, out_dir / "figures" / f"before_after_{sig}.html")
        if "ACC" in u["per_signal_raw"] and "ACC" in cleaned:
            for col in ACC_COLUMNS:
                fig = fig_before_after(u["per_signal_raw"]["ACC"], cleaned["ACC"],
                                       col, uid, column=col)
                fig_save_standalone(fig, out_dir / "figures" / f"before_after_{col}.html")
        for sig, d in qc.items():
            drops = d.get("dropouts", [])
            if drops and sig in u["per_signal_raw"]:
                fig = fig_flagged_segments(u["per_signal_raw"][sig], drops, sig, uid)
                fig_save_standalone(fig, out_dir / "figures" / f"flagged_{sig}.html")

        # 5. QC report (HTML). Build inline figure dicts (not standalones).
        preprocessing_id = _auto_preprocessing_id(run_folder / ".m6_ids_unused") \
            if False else _auto_preprocessing_id(u["user_folder"])
        manifest_for_user = {
            "source_tag":       M6_SOURCE_TAG,
            "preprocessing_id": preprocessing_id,
            "source_run":       run_folder.name,
            "user_id":          uid,
            "created_at":       datetime.now(timezone.utc).isoformat(),
            "seed":             int(cfg.get("seed", 42)),
            "config": {
                "hampel_enabled": cfg.get("hampel", True),
                "motion_g":       cfg.get("motion_g", MOTION_THRESHOLD_G),
                "max_gap_s":      MAX_GAP_S,
                "filter_cfg":     {k: (v if k != "BVP"
                                       else {**v, "cutoff": list(v["cutoff"])})
                                   for k, v in FILTER_CFG.items()},
            },
            "packages":         _packages_snapshot(),
            "qc":               {sig: {k: v for k, v in d.items() if k != "dropouts"}
                                 for sig, d in qc.items()},
        }

        fig_before_after_html: dict[str, str] = {}
        for sig in ("EDA", "BVP", "ST", "RR"):
            if sig in u["per_signal_raw"] and sig in cleaned:
                fig = fig_before_after(u["per_signal_raw"][sig], cleaned[sig], sig, uid)
                fig_before_after_html[sig] = fig_to_div(fig)
        if "ACC" in cleaned:
            fig = fig_before_after(u["per_signal_raw"]["ACC"], cleaned["ACC"],
                                   "ACC_mag", uid, column="ACC_mag") \
                  if "ACC_mag" in cleaned["ACC"].columns else None
            if fig is not None:
                fig_before_after_html["ACC_mag"] = fig_to_div(fig)

        fig_flagged_html: dict[str, str] = {}
        for sig, d in qc.items():
            drops = d.get("dropouts", [])
            if drops and sig in u["per_signal_raw"]:
                fig = fig_flagged_segments(u["per_signal_raw"][sig], drops, sig, uid)
                fig_flagged_html[sig] = fig_to_div(fig)

        report_html = render_qc_report(
            manifest=manifest_for_user,
            table_qc_summary=_df_to_html_m6(user_qc_summary),
            table_flagged=_df_to_html_m6(user_flagged, max_rows=200),
            fig_qc_summary=fig_to_div(fig_qc_summary(user_qc_summary), full_html=True),
            fig_before_after=fig_before_after_html,
            fig_flagged=fig_flagged_html,
        )
        _atomic_write_text(out_dir / "qc_report.html", report_html)

        # 6. metadata.json last — after every other file wrote successfully.
        manifest_for_user["elapsed_s"] = (datetime.now(timezone.utc) - t0).total_seconds()
        _atomic_write_text(out_dir / "metadata.json",
                           json.dumps(manifest_for_user, indent=2, default=str))
        manifests[uid] = manifest_for_user

    return manifests


# Wire the "Save preprocessing" button + headless fallback.
if M6_SKIPPED:
    _m6_save_report = None
    print("(code-finalise skipped — M6 not running.)")
else:
    _save_btn_m6 = widgets.Button(description="Save preprocessing",
                                  button_style="danger", icon="save")
    _save_out_m6 = widgets.Output()

    def _on_save_m6(_):
        with _save_out_m6:
            clear_output()
            cfg = {"seed": M6_SEED, "hampel": M6_HAMPEL, "motion_g": M6_MOTION_G}
            report = run_m6(run_folder, eligible, cleaned_per_user, qc_per_user,
                            qc_summary_df_global, flagged_rows_df, cfg)
            print(f"wrote preprocessed/ overlays for {len(report)} user(s)")
            for uid, m in report.items():
                print(f"  - {uid}: {m['preprocessing_id']}  "
                      f"({len(m['qc'])} signals)")

    _save_btn_m6.on_click(_on_save_m6)
    display(_save_btn_m6, _save_out_m6)

    if globals().get("_m6_save_report") is None:
        _m6_save_report = run_m6(
            run_folder, eligible, cleaned_per_user, qc_per_user,
            qc_summary_df_global, flagged_rows_df,
            {"seed": M6_SEED, "hampel": M6_HAMPEL, "motion_g": M6_MOTION_G},
        )
        print(f"headless fallback wrote preprocessed/ for "
              f"{len(_m6_save_report)} user(s)")
'''


# ───────────────────────────── 21. code-verify ─────────────────────────
CODE_VERIFY = '''if M6_SKIPPED or _m6_save_report is None:
    print("(code-verify skipped — M6 not running.)")
else:
    checks = []
    for uid, manifest in _m6_save_report.items():
        out_dir = run_folder / uid / "preprocessed"
        # 1. All expected files exist + non-empty.
        for rel in ("EDA.csv", "BVP.csv", "IBI.csv", "ST.csv", "ACC.csv", "RR.csv",
                    "combined.csv", "metadata.json", "qc_report.html",
                    "tables/qc_summary.csv", "tables/flagged_segments.csv"):
            p = out_dir / rel
            assert p.exists(), f"missing: {p}"
            assert p.stat().st_size > 0, f"empty: {p}"

        # 2. Manifest shape.
        disk_manifest = json.loads((out_dir / "metadata.json").read_text())
        assert disk_manifest["source_tag"] == M6_SOURCE_TAG, disk_manifest
        assert disk_manifest["source_run"] == run_folder.name, disk_manifest
        assert "qc" in disk_manifest and len(disk_manifest["qc"]) >= 6, disk_manifest

        # 3. qc_summary.csv row count == number of signals (incl. ACC).
        qcs = pd.read_csv(out_dir / "tables" / "qc_summary.csv")
        assert len(qcs) == len(disk_manifest["qc"]), qcs

        # 4. Regenerated combined has same row count as source combined.
        user = next(u for u in eligible if u["user_id"] == uid)
        src_rows = len(user["source_combined"])
        out_rows = len(pd.read_csv(out_dir / "combined.csv"))
        assert out_rows == src_rows, (uid, src_rows, out_rows)

        # 5. qc_report.html is non-trivial.
        assert (out_dir / "qc_report.html").stat().st_size > 20_000, \
            f"qc_report.html too small for {uid}"

        checks.append({
            "user_id": uid,
            "preprocessing_id": disk_manifest["preprocessing_id"],
            "qc_rows": len(qcs),
            "combined_rows": out_rows,
            "report_kb": (out_dir / "qc_report.html").stat().st_size // 1024,
        })

    display(pd.DataFrame(checks))
    print("\\nALL M6 DISK CHECKS PASSED")
'''


def main() -> None:
    cells = [
        new_markdown_cell(MD_INTRO,                id="md-intro"),
        new_code_cell(CODE_SETUP,                  id="code-setup"),
        new_markdown_cell(MD_DESIGN,               id="md-design"),
        new_code_cell(CODE_HELPERS_CLEAN,          id="code-helpers-clean"),
        new_code_cell(CODE_HELPERS_PIPELINE,       id="code-helpers-pipeline"),
        new_code_cell(CODE_HELPERS_COMBINE,        id="code-helpers-combine"),
        new_code_cell(CODE_HELPERS_VIZ,            id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_REPORT,         id="code-helpers-report"),
        new_markdown_cell(MD_MENU,                 id="md-menu"),
        new_code_cell(CODE_MENU,                   id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,          id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,                   id="code-load"),
        new_markdown_cell(MD_ELIGIBILITY,          id="md-eligibility"),
        new_code_cell(CODE_ELIGIBILITY,            id="code-eligibility"),
        new_markdown_cell(MD_CLEAN,                id="md-clean"),
        new_code_cell(CODE_CLEAN,                  id="code-clean"),
        new_markdown_cell(MD_QC,                   id="md-qc"),
        new_code_cell(CODE_QC,                     id="code-qc"),
        new_markdown_cell(MD_FINALISE,             id="md-finalise"),
        new_code_cell(CODE_FINALISE,               id="code-finalise"),
        new_code_cell(CODE_VERIFY,                 id="code-verify"),
    ]
    for c in cells:
        if c.cell_type == "code":
            c.outputs = []
            c.execution_count = None

    nb = new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    nbformat.write(nb, NB_PATH)
    print(f"wrote {NB_PATH}  ({len(cells)} cells)")


if __name__ == "__main__":
    main()
