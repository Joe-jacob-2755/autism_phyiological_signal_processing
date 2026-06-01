"""One-shot builder for 05_M5_eda.ipynb.

Builds via nbformat (rather than NotebookEdit) because OneDrive + VS Code
can race on cell-level edits; nbformat writes the whole file in one rename.

Run:  python backend/notebooks/_build_m5_notebook.py

This script is removed once the notebook builds and runs cleanly headless.
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "05_M5_eda.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 05 · M5 Exploratory Data Analysis — descriptive, bivariate, multivariate, temporal, recovery, narrative

**What M5 produces.** A self-contained, interactive HTML report (`report.html`) plus structured JSON / CSV stats under `data/runs/<run_id>/eda/EDA-YYYYMMDD-HHMMSS-NNNN/`. The report answers: are signals in physiological range, are emotion labels balanced enough to learn from, do signals actually differ across emotions, are demographic subgroups represented as we intended, is there drift / missingness / sensor disconnect, **and how does each signal behave around events** (does it return to baseline? how long? how stable is the baseline itself?).

**Read-only.** M5 never modifies M1–M4 outputs. It writes only into `eda/EDA-*/`.

**Eight sections** (also section structure of `report.html`):

1. **Univariate / Descriptive** — per-signal × per-user × per-emotion × per-demographic stats; label balance; signal validity; demographic balance.
2. **Bivariate** — signal × signal correlations; signal × emotion (KW + pairwise MWU + FDR + effect sizes); signal × demographic (KS + Cliff's δ); emotion × emotion (transition matrices).
3. **Multivariate** — Pearson + Spearman heatmap with hierarchical clustering; partial correlations; PCA; t-SNE on per-event window means.
4. **Temporal** — event density, drift, autocorrelation, Welch PSD.
5. **Post-event recovery & baseline drift** — per-event return-to-baseline times, sustained-shift detection, per-user baseline-drift cadence.
6. **Per-user / per-emotion deep dives** — full sections + sticky TOC.
7. **Statistical-test catalogue** — every test, sorted by effect size, with FDR-corrected q-values.
8. **Quality flags & recommended actions** — info / warn / error severity with remediation hints.

**Optional.** If the run on disk has zero annotated users, M5 skips with a friendly message (sentinel pattern shared with M4).

**Troubleshooting.** See [`ERROR_LOG.md`](ERROR_LOG.md)."""

# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Notebook-local paths (relative to backend/ which is the working dir when
# nbclient executes).
RUNS_ROOT = Path("data/runs")

# Canonical signal names / column map shared with M1/M2/M3/M4. Combined CSV
# is at 64 Hz; per-signal CSVs are at native sample rate.
SIGNAL_NAMES = ["EDA", "BVP", "IBI", "ST", "ACC", "RR"]
SIGNAL_COLUMN = {
    "EDA": "EDA_uS",  "BVP": "BVP_nT",  "IBI": "IBI_ms",
    "ST":  "ST_degC", "RR":  "RR_brpm",
    "ACC_X": "ACC_X_g", "ACC_Y": "ACC_Y_g", "ACC_Z": "ACC_Z_g",
}
# Signals with a single canonical column on combined.csv. ACC has three
# axes — handled separately downstream where needed.
COMBINED_NUMERIC_SIGNALS = ["EDA", "BVP", "IBI", "ST", "RR"]

# Physiological spec ranges from CLAUDE.md (used for §A6 validity).
SIGNAL_SPECS = {
    "EDA":   {"unit": "uS",   "min":  0.01, "max":  30.0,  "rate_hz":  4},
    "BVP":   {"unit": "nT",   "min": -300.0, "max": 300.0, "rate_hz": 64},
    "IBI":   {"unit": "ms",   "min":  300.0, "max": 1500.0, "rate_hz":  0},   # event-based
    "ST":    {"unit": "degC", "min":   25.0, "max":   40.0, "rate_hz":  4},
    "ACC_X": {"unit": "g",    "min":  -4.0,  "max":   4.0,  "rate_hz": 32},
    "ACC_Y": {"unit": "g",    "min":  -4.0,  "max":   4.0,  "rate_hz": 32},
    "ACC_Z": {"unit": "g",    "min":  -4.0,  "max":   4.0,  "rate_hz": 32},
    "RR":    {"unit": "brpm", "min":  10.0,  "max":  40.0,  "rate_hz":  1},
}

# Colour for every emotion — same palette used by M2/M3/M4 viz, lifted here
# verbatim. TODO: lift into backend/core/constants.py (shared by M2/M3/M4/M5).
EMOTION_COLORS: dict[str, str] = {
    "Happy":    "#FFD23F",
    "Anger":    "#E63946",
    "Fear":     "#8338EC",
    "Sad":      "#457B9D",
    "Disgust":  "#6A994E",
    "Surprise": "#F4A261",
    "Hunger":   "#B5651D",
    "Thirst":   "#48CAE4",
    "Toilet":   "#A98467",
    "Tired":    "#9D8189",
    "SIB":      "#9D0208",
    "ATO":      "#D00000",
    "GAB":      "#F48C06",
}
EMOTION_CATEGORY = {
    "Happy": "affective", "Anger": "affective", "Fear": "affective",
    "Sad": "affective", "Disgust": "affective", "Surprise": "affective",
    "Hunger": "need", "Thirst": "need", "Toilet": "need", "Tired": "need",
    "SIB": "behavioural", "ATO": "behavioural", "GAB": "behavioural",
}

# Demographic targets from CLAUDE.md — used by §A7 demographic balance audit.
DEMOGRAPHIC_TARGETS = {
    "gender":        {"Male": 0.75, "Female": 0.22, "Non-binary": 0.03},
    "communication": {"Verbal": 0.55, "MinimallyVerbal": 0.25, "NonVerbal": 0.20},
    "severity":      {"Low": 1/3, "Medium": 1/3, "Severe": 1/3},
}

# Tag written into every EDA report's manifest.json so downstream can detect
# the origin. Bump if the layout changes.
EDA_SOURCE_TAG = "m5_v1"

# Defaults — overridable from the researcher menu below.
DEFAULT_SEED = 42
MIN_USERS_FOR_RUN = 1   # M5 can analyse a single user; richer comparisons
                        # need 2+ but we never block at the eligibility gate.

# Recovery-dynamics defaults (see §D5/D6/D7 in the plan).
DEFAULT_RECOVERY_W_PRE  = 30.0   # seconds before event_start used as baseline
DEFAULT_RECOVERY_W_POST = 120.0  # seconds searched after event_end for return
DEFAULT_RECOVERY_K      = 1.5    # band half-width in MAD units
DEFAULT_LATE_WINDOW     = (30.0, 90.0)
DEFAULT_DRIFT_WINDOW_S  = 300.0
DEFAULT_DRIFT_K         = 2.0
DEFAULT_DRIFT_LEVENE_ALPHA = 0.05
'''

# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## 1. Design — what M5 writes, where, and how it's structured

### Output layout

```
RUN-XXX/eda/EDA-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                 # source_run, source_split (optional), config, packages, seed, timing
  report.html                   # the deliverable — interactive jinja2-rendered HTML, CDN-hosted plotly.js
  stats/
    descriptive.json            # §A — per-signal × {run,user,emotion,demographic} stats
    bivariate.json              # §B — KW / MWU / FDR-corrected q / effect sizes
    correlations.json           # §C — Pearson + Spearman + partial corr + mutual information
    temporal.json               # §D1–D4 — drift slope, autocorr, Welch PSD peaks
    recovery.json               # §D5–D7 — per-event recovery times, sustained shift, baseline drift
    quality_flags.json          # info / warn / error severity flags + remediation
  tables/
    label_balance.csv           # one row per (user, emotion)
    demographic_balance.csv     # observed vs target proportions + chi-squared
    per_user_summary.csv        # one row per user
    event_index.csv             # one row per event (uid, emotion, start, end, duration)
    event_recovery.csv          # one row per (event, signal): baseline_pre, recovery_time_s, status, late_shift, signed_effect
    baseline_drift.csv          # one row per detected re-baseline: uid, signal, rebaseline_at_s, anchor_at_s, horizon_s
  figures/                      # standalone .html for every interactive figure
    timeline_<uid>.html
    correlation_heatmap.html
    box_<signal>.html
    kde_<signal>.html
    pca_biplot.html
    tsne_embedding.html
    sunburst_categories.html
    sankey_transitions.html
    demographic_balance.html
    health_gauge_<uid>.html
    recovery_cdf_<signal>.html
    baseline_drift_<uid>.html
    psd_<signal>.html
```

### JSON contract — every numeric metric is dual-keyed

```json
"EDA": {"mean": {"machine": 5.213847, "display": "5.21 µS"}, ...}
```

`machine` = raw Python float / int / list. Downstream code (M6, dashboards, the React frontend) reads `.machine`. `display` = pre-formatted string with units + precision. The HTML report and any human-facing surface reads `.display` so it never has to re-format.

### Sticky TOC + per-user / per-emotion deep dives

`report.html` ships with a left-rail sticky `<nav>` linking every top-level section *and* every per-user / per-emotion deep-dive anchor (`#user-<uid>`, `#emotion-<name>`). Anchors are stable so links in writeups don't rot."""

# ───────────────────────────── 4. code-helpers-stats ───────────────────
CODE_HELPERS_STATS = r'''import math
from typing import Sequence

import scipy.stats as ss


def _fmt_metric(value, unit: str = "", precision: int = 3) -> str:
    """Render a number for human display. Handles NaN, ints, scientific notation."""
    if value is None:
        return "—"
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return f"{int(value):,}{(' ' + unit) if unit else ''}"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "∞" if v > 0 else "-∞"
    if abs(v) >= 10000 or (abs(v) > 0 and abs(v) < 1e-3):
        return f"{v:.{precision}e}{(' ' + unit) if unit else ''}"
    return f"{v:.{precision}f}{(' ' + unit) if unit else ''}"


def md(machine, display=None, *, unit: str = "", precision: int = 3):
    """Build a {machine, display} dual-key entry. ``display`` defaults to a
    formatted version of ``machine`` using ``_fmt_metric``."""
    if display is None:
        display = _fmt_metric(machine, unit=unit, precision=precision)
    if isinstance(machine, (np.floating, np.integer)):
        machine = machine.item()
    return {"machine": machine, "display": display}


def summarise(series: pd.Series, unit: str = "") -> dict:
    """Robust + classical summary stats for a numeric series. NaN-tolerant."""
    s = pd.Series(series).astype(float)
    n = int(s.size)
    n_nan = int(s.isna().sum())
    valid = s.dropna()
    if valid.empty:
        empty = md(float("nan"), unit=unit)
        return {
            "n": md(n), "n_nan": md(n_nan),
            "pct_nan": md(100.0, "100.00%"),
            "mean": empty, "median": empty, "std": empty, "mad": empty,
            "p05": empty, "p25": empty, "p75": empty, "p95": empty,
            "iqr": empty, "skew": empty, "kurtosis": empty,
            "min": empty, "max": empty,
        }
    arr = valid.to_numpy()
    return {
        "n":        md(n),
        "n_nan":    md(n_nan),
        "pct_nan":  md(100.0 * n_nan / n if n else 0.0,
                       f"{100.0 * n_nan / n if n else 0:.2f}%"),
        "mean":     md(float(np.mean(arr)),    unit=unit),
        "median":   md(float(np.median(arr)),  unit=unit),
        "std":      md(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, unit=unit),
        "mad":      md(float(ss.median_abs_deviation(arr)), unit=unit),
        "p05":      md(float(np.percentile(arr,  5)), unit=unit),
        "p25":      md(float(np.percentile(arr, 25)), unit=unit),
        "p75":      md(float(np.percentile(arr, 75)), unit=unit),
        "p95":      md(float(np.percentile(arr, 95)), unit=unit),
        "iqr":      md(float(np.percentile(arr, 75) - np.percentile(arr, 25)), unit=unit),
        "skew":     md(float(ss.skew(arr))     if arr.size > 2 else float("nan")),
        "kurtosis": md(float(ss.kurtosis(arr)) if arr.size > 3 else float("nan")),
        "min":      md(float(np.min(arr)), unit=unit),
        "max":      md(float(np.max(arr)), unit=unit),
    }


def kw_per_signal(values_by_group: dict[str, np.ndarray]) -> dict:
    """Kruskal–Wallis across emotion groups for one signal. Returns
    {H, p, eta_squared, n_groups, total_n, status}.
    """
    groups = [np.asarray(v, dtype=float) for v in values_by_group.values()
              if np.asarray(v, dtype=float).size >= 3]
    if len(groups) < 2:
        return {"status": md("skipped — need ≥2 groups with n≥3"),
                "H": md(float("nan")), "p": md(float("nan")),
                "eta_squared": md(float("nan")),
                "n_groups": md(len(groups)),
                "total_n": md(int(sum(g.size for g in groups)))}
    H, p = ss.kruskal(*groups, nan_policy="omit")
    total_n = int(sum(g.size for g in groups))
    k = len(groups)
    # Tomczak & Tomczak 2014 eta² for KW.
    eta_sq = (H - k + 1) / (total_n - k) if total_n > k else float("nan")
    return {
        "status":      md("ok"),
        "H":           md(float(H)),
        "p":           md(float(p), display=_fmt_pvalue(float(p))),
        "eta_squared": md(float(eta_sq)),
        "n_groups":    md(k),
        "total_n":     md(total_n),
    }


def _rank_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """Mann–Whitney U → rank-biserial r (Wendt 1972)."""
    n1, n2 = a.size, b.size
    if n1 == 0 or n2 == 0:
        return float("nan")
    U, _ = ss.mannwhitneyu(a, b, alternative="two-sided")
    return float(1 - (2 * U) / (n1 * n2))


def _fmt_pvalue(p: float) -> str:
    if p != p:        # NaN
        return "NaN"
    if p < 1e-4:
        return "<0.0001"
    if p < 1e-3:
        return f"{p:.4f}"
    return f"{p:.3f}"


def mwu_pairwise_with_fdr(values_by_group: dict[str, np.ndarray]) -> list[dict]:
    """All pairwise Mann–Whitney U with Benjamini–Hochberg FDR correction.
    Returns list of {a, b, U, p, q, effect_size, status} dicts.
    """
    names = sorted(values_by_group.keys())
    rows: list[dict] = []
    pvals: list[float] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = np.asarray(values_by_group[names[i]], dtype=float)
            b = np.asarray(values_by_group[names[j]], dtype=float)
            a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
            if a.size < 3 or b.size < 3:
                rows.append({
                    "a": names[i], "b": names[j], "n_a": int(a.size), "n_b": int(b.size),
                    "U": float("nan"), "p": float("nan"),
                    "effect_size_r": float("nan"),
                    "status": "skipped — n<3",
                })
                pvals.append(float("nan"))
                continue
            U, p = ss.mannwhitneyu(a, b, alternative="two-sided")
            r = _rank_biserial(a, b)
            rows.append({
                "a": names[i], "b": names[j], "n_a": int(a.size), "n_b": int(b.size),
                "U": float(U), "p": float(p), "effect_size_r": r,
                "status": "ok",
            })
            pvals.append(float(p))
    if not rows:
        return rows
    valid = [(i, p) for i, p in enumerate(pvals) if not (p != p)]
    if valid:
        ps = np.array([p for _, p in valid])
        try:
            qs = ss.false_discovery_control(ps, method="bh")
        except AttributeError:
            qs = ps  # very old scipy — fall back to raw p as q
        for (i, _), q in zip(valid, qs):
            rows[i]["q"] = float(q)
    for r in rows:
        r.setdefault("q", float("nan"))
    # Wrap into machine/display.
    out = []
    for r in rows:
        out.append({
            "a": r["a"], "b": r["b"],
            "n_a": md(r["n_a"]), "n_b": md(r["n_b"]),
            "U":   md(r["U"]),
            "p":   md(r["p"], display=_fmt_pvalue(r["p"])),
            "q":   md(r["q"], display=_fmt_pvalue(r["q"])),
            "effect_size_r": md(r["effect_size_r"]),
            "status": md(r["status"]),
        })
    return out


def pearson_with_ci(x: np.ndarray, y: np.ndarray, alpha: float = 0.05) -> dict:
    """Pearson r + Fisher-z 95% CI."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = x.size
    if n < 4:
        return {"r": md(float("nan")), "p": md(float("nan")),
                "ci_lo": md(float("nan")), "ci_hi": md(float("nan")),
                "n": md(n), "status": md("skipped — n<4")}
    r, p = ss.pearsonr(x, y)
    z = math.atanh(r) if abs(r) < 1 else math.copysign(math.inf, r)
    se = 1.0 / math.sqrt(n - 3)
    crit = ss.norm.ppf(1 - alpha / 2)
    lo, hi = math.tanh(z - crit * se), math.tanh(z + crit * se)
    return {
        "r":     md(float(r)),
        "p":     md(float(p), display=_fmt_pvalue(float(p))),
        "ci_lo": md(float(lo)),
        "ci_hi": md(float(hi)),
        "n":     md(int(n)),
        "status": md("ok"),
    }


def spearman_rho(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = x.size
    if n < 4:
        return {"rho": md(float("nan")), "p": md(float("nan")),
                "n": md(n), "status": md("skipped — n<4")}
    rho, p = ss.spearmanr(x, y)
    return {
        "rho": md(float(rho)),
        "p":   md(float(p), display=_fmt_pvalue(float(p))),
        "n":   md(int(n)),
        "status": md("ok"),
    }


def partial_correlation(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    """Partial correlation of x and y controlling for z, computed via the
    formula r_xy.z = (r_xy − r_xz r_yz) / sqrt((1−r_xz²)(1−r_yz²)).
    No statsmodels dependency.
    """
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float); z = np.asarray(z, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    x, y, z = x[mask], y[mask], z[mask]
    n = x.size
    if n < 5:
        return {"r": md(float("nan")), "n": md(n), "status": md("skipped — n<5")}
    rxy = float(ss.pearsonr(x, y)[0])
    rxz = float(ss.pearsonr(x, z)[0])
    ryz = float(ss.pearsonr(y, z)[0])
    denom = math.sqrt(max(0.0, (1 - rxz**2) * (1 - ryz**2)))
    if denom == 0:
        return {"r": md(float("nan")), "n": md(n), "status": md("denominator zero")}
    return {"r": md((rxy - rxz * ryz) / denom), "n": md(n), "status": md("ok")}


def chi2_uniform(observed: dict[str, int]) -> dict:
    """Chi² goodness-of-fit vs uniform. Returns {chi2, p, dof, cramers_v}."""
    counts = np.asarray(list(observed.values()), dtype=float)
    n = float(counts.sum())
    k = counts.size
    if n == 0 or k < 2:
        return {"chi2": md(float("nan")), "p": md(float("nan")),
                "dof": md(0), "cramers_v": md(float("nan")),
                "status": md("skipped — n=0 or k<2")}
    expected = np.full(k, n / k)
    chi2, p = ss.chisquare(counts, f_exp=expected)
    v = math.sqrt(chi2 / (n * (k - 1))) if (k - 1) > 0 else float("nan")
    return {
        "chi2": md(float(chi2)),
        "p":    md(float(p), display=_fmt_pvalue(float(p))),
        "dof":  md(int(k - 1)),
        "cramers_v": md(float(v)),
        "status": md("ok"),
    }


def cramers_v(contingency: np.ndarray) -> float:
    chi2, _, _, _ = ss.chi2_contingency(contingency)
    n = contingency.sum()
    r, k = contingency.shape
    denom = n * (min(r, k) - 1)
    return float(math.sqrt(chi2 / denom)) if denom > 0 else float("nan")


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's δ — non-parametric effect size for two samples.
    O((n_a + n_b) log n_b) via searchsorted on a sorted b.
    """
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    b_sorted = np.sort(b)
    # For each a_i: count of b strictly less than / strictly greater than a_i.
    n_lt = np.searchsorted(b_sorted, a, side="left")
    n_gt = b.size - np.searchsorted(b_sorted, a, side="right")
    n_more = int(n_lt.sum())
    n_less = int(n_gt.sum())
    return float((n_more - n_less) / (a.size * b.size))


def ks_pairwise(values_by_group: dict[str, np.ndarray]) -> list[dict]:
    """All pairwise KS two-sample tests; effect size = Cliff's δ."""
    names = sorted(values_by_group.keys())
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a = np.asarray(values_by_group[names[i]], dtype=float)
            b = np.asarray(values_by_group[names[j]], dtype=float)
            a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
            if a.size < 3 or b.size < 3:
                out.append({
                    "a": names[i], "b": names[j],
                    "D": md(float("nan")), "p": md(float("nan")),
                    "cliffs_delta": md(float("nan")),
                    "n_a": md(int(a.size)), "n_b": md(int(b.size)),
                    "status": md("skipped — n<3"),
                })
                continue
            D, p = ss.ks_2samp(a, b)
            out.append({
                "a": names[i], "b": names[j],
                "D": md(float(D)),
                "p": md(float(p), display=_fmt_pvalue(float(p))),
                "cliffs_delta": md(cliffs_delta(a, b)),
                "n_a": md(int(a.size)), "n_b": md(int(b.size)),
                "status": md("ok"),
            })
    return out


# ─── §D5/D6/D7 helpers ────────────────────────────────────────────────

def _rolling_median(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    """Rolling-median over an irregularly-sampled series. O(n log n)."""
    out = np.empty(t.size)
    half = window_s / 2.0
    for i, ti in enumerate(t):
        mask = (t >= ti - half) & (t <= ti + half)
        slab = x[mask]
        out[i] = float(np.nanmedian(slab)) if slab.size > 0 else np.nan
    return out


def recovery_time(t: np.ndarray, x: np.ndarray,
                  event_start: float, event_end: float,
                  *, w_pre: float = 30.0, w_post: float = 120.0,
                  k: float = 1.5, settle_s: float = 10.0,
                  roll_s: float = 5.0) -> dict:
    """Per-event return-to-baseline metrics (§D5).

    Returns dict with machine/display keys:
      baseline_pre, mad_pre, recovery_time_s, recovery_status,
      signed_effect (median_during − baseline_pre) / mad_pre.
    """
    t = np.asarray(t, dtype=float); x = np.asarray(x, dtype=float)
    # Pre-event baseline window.
    mpre = (t >= event_start - w_pre) & (t < event_start)
    pre = x[mpre]; pre = pre[~np.isnan(pre)]
    if pre.size < 3:
        return {
            "baseline_pre":     md(float("nan")),
            "mad_pre":          md(float("nan")),
            "recovery_time_s":  md(float("nan")),
            "recovery_status":  md("skipped — pre n<3"),
            "signed_effect":    md(float("nan")),
        }
    baseline = float(np.median(pre))
    mad = float(ss.median_abs_deviation(pre))
    if mad == 0:
        mad = max(1e-9, float(np.std(pre)))
    band = k * mad

    # During-event values.
    mdur = (t >= event_start) & (t <= event_end)
    during = x[mdur]; during = during[~np.isnan(during)]
    signed = (float(np.median(during)) - baseline) / mad if during.size > 0 else float("nan")

    # Post-event window: scan rolling median for return to band.
    mpost = (t > event_end) & (t <= event_end + w_post)
    tp = t[mpost]; xp = x[mpost]
    if tp.size < 3:
        return {
            "baseline_pre":     md(baseline, "", precision=3),
            "mad_pre":          md(mad,      "", precision=3),
            "recovery_time_s":  md(float("nan")),
            "recovery_status":  md("skipped — post n<3"),
            "signed_effect":    md(signed),
        }
    rm = _rolling_median(tp, xp, roll_s)
    in_band = np.abs(rm - baseline) < band
    # Find the first index where in_band stays True for at least settle_s.
    t_recovery = float("nan")
    if in_band.any():
        for i in range(in_band.size):
            if not in_band[i]:
                continue
            t_settle_end = tp[i] + settle_s
            j = i
            while j < tp.size and tp[j] <= t_settle_end:
                if not in_band[j]:
                    break
                j += 1
            else:
                # Hit the right edge of the window — accept if covered settle_s.
                if (tp[-1] - tp[i]) >= settle_s * 0.5 and in_band[i:].all():
                    t_recovery = float(tp[i])
                    break
                continue
            if j > i and tp[j - 1] - tp[i] >= settle_s and in_band[i:j].all():
                t_recovery = float(tp[i])
                break

    if not np.isnan(t_recovery):
        rt = t_recovery - event_end
        status = "recovered"
    else:
        rt = float("nan")
        valid_post = xp[~np.isnan(xp)]
        post_mean = float(np.mean(valid_post)) if valid_post.size else baseline
        if post_mean > baseline + band:
            status = "elevated_persistent"
        elif post_mean < baseline - band:
            status = "depressed_persistent"
        else:
            # Crossed the band but never settled.
            crossings = int(np.sum(np.diff(in_band.astype(int)) != 0))
            status = "oscillating" if crossings >= 3 else "non_recovered"
    return {
        "baseline_pre":     md(baseline,  "", precision=3),
        "mad_pre":          md(mad,       "", precision=3),
        "recovery_time_s":  md(rt, display=_fmt_metric(rt, "s") if not np.isnan(rt) else "—"),
        "recovery_status":  md(status),
        "signed_effect":    md(signed),
    }


def sustained_shift(t: np.ndarray, x: np.ndarray,
                    event_end: float, baseline_pre: float, mad_pre: float,
                    *, late_window: tuple[float, float] = (30.0, 90.0),
                    pre_window_for_test: tuple[float, float] = (-30.0, 0.0),
                    event_start: float | None = None) -> dict:
    """§D6 sustained shift: late_window mean vs baseline + MWU on samples.

    Returns dict with late_shift, mwu_p, effect_size_r, n_late.
    """
    t = np.asarray(t, dtype=float); x = np.asarray(x, dtype=float)
    lo, hi = event_end + late_window[0], event_end + late_window[1]
    mlate = (t >= lo) & (t <= hi)
    late = x[mlate]; late = late[~np.isnan(late)]
    if late.size < 3 or np.isnan(baseline_pre):
        return {
            "late_shift":      md(float("nan")),
            "mwu_p":           md(float("nan")),
            "effect_size_r":   md(float("nan")),
            "n_late":          md(int(late.size)),
            "status":          md("skipped — late n<3 or no baseline"),
        }
    late_shift = float(np.mean(late) - baseline_pre)
    # Pull pre-window samples from the user series.
    if event_start is None:
        return {
            "late_shift":      md(late_shift),
            "mwu_p":           md(float("nan")),
            "effect_size_r":   md(float("nan")),
            "n_late":          md(int(late.size)),
            "status":          md("late_shift only — no event_start for MWU"),
        }
    mpre = (t >= event_start + pre_window_for_test[0]) & (t < event_start + pre_window_for_test[1])
    pre = x[mpre]; pre = pre[~np.isnan(pre)]
    if pre.size < 3:
        return {
            "late_shift":    md(late_shift),
            "mwu_p":         md(float("nan")),
            "effect_size_r": md(float("nan")),
            "n_late":        md(int(late.size)),
            "status":        md("late_shift only — pre n<3"),
        }
    U, p = ss.mannwhitneyu(late, pre, alternative="two-sided")
    r = _rank_biserial(late, pre)
    return {
        "late_shift":    md(late_shift),
        "mwu_p":         md(float(p), display=_fmt_pvalue(float(p))),
        "effect_size_r": md(float(r)),
        "n_late":        md(int(late.size)),
        "status":        md("ok"),
    }


def baseline_drift(t: np.ndarray, x: np.ndarray,
                   *, window_s: float = 300.0, k_drift: float = 2.0,
                   levene_alpha: float = 0.05) -> dict:
    """§D7 baseline drift / re-baseline cadence detection.

    Returns dict with rebaselines (list of {anchor_at_s, rebaseline_at_s, horizon_s}),
    n_rebaselines, mean_horizon_s, max_horizon_s, total_duration_s.
    """
    t = np.asarray(t, dtype=float); x = np.asarray(x, dtype=float)
    mask = ~np.isnan(x)
    t = t[mask]; x = x[mask]
    if t.size < 30:
        return {
            "rebaselines":            [],
            "n_rebaselines":          md(0),
            "mean_horizon_s":         md(float("nan")),
            "max_horizon_s":          md(float("nan")),
            "total_duration_s":       md(float(t[-1] - t[0]) if t.size > 1 else 0.0, "s"),
            "status":                 md("skipped — n<30"),
        }
    duration = float(t[-1] - t[0])
    # Sliding windows by time, no overlap (each window_s long).
    starts = np.arange(t[0], t[-1] - window_s, window_s / 2.0)
    if starts.size == 0:
        return {
            "rebaselines":            [],
            "n_rebaselines":          md(0),
            "mean_horizon_s":         md(float("nan")),
            "max_horizon_s":          md(float(duration), "s"),
            "total_duration_s":       md(duration, "s"),
            "status":                 md("ok — single window covers session"),
        }
    rebaselines: list[dict] = []
    anchor_idx = 0  # index into ``starts``
    anchor_start = starts[0]
    anchor_slab = x[(t >= anchor_start) & (t < anchor_start + window_s)]
    if anchor_slab.size < 5:
        return {
            "rebaselines":            [],
            "n_rebaselines":          md(0),
            "mean_horizon_s":         md(float("nan")),
            "max_horizon_s":          md(float(duration), "s"),
            "total_duration_s":       md(duration, "s"),
            "status":                 md("skipped — first window too sparse"),
        }
    anchor_med = float(np.median(anchor_slab))
    anchor_mad = float(ss.median_abs_deviation(anchor_slab)) or max(1e-9, float(np.std(anchor_slab)))
    last_anchor_t = float(anchor_start)
    for i in range(anchor_idx + 1, starts.size):
        s = starts[i]
        slab = x[(t >= s) & (t < s + window_s)]
        if slab.size < 5:
            continue
        med = float(np.median(slab))
        if abs(med - anchor_med) <= k_drift * anchor_mad:
            continue
        try:
            _, p = ss.levene(anchor_slab, slab, center="median")
        except Exception:
            p = 1.0
        if p < levene_alpha:
            rebaselines.append({
                "anchor_at_s":     md(float(last_anchor_t), "s"),
                "rebaseline_at_s": md(float(s),             "s"),
                "horizon_s":       md(float(s - last_anchor_t), "s"),
            })
            # Promote new anchor.
            anchor_slab = slab
            anchor_med = med
            anchor_mad = float(ss.median_abs_deviation(slab)) or max(1e-9, float(np.std(slab)))
            last_anchor_t = float(s)
    horizons = [r["horizon_s"]["machine"] for r in rebaselines]
    if not horizons:
        # No re-baseline triggered → entire session is one stationarity horizon.
        horizons = [duration]
    return {
        "rebaselines":      rebaselines,
        "n_rebaselines":    md(len(rebaselines)),
        "mean_horizon_s":   md(float(np.mean(horizons)), "s"),
        "max_horizon_s":    md(float(np.max(horizons)),  "s"),
        "total_duration_s": md(duration, "s"),
        "status":           md("ok"),
    }


# ─── Inline self-tests — keep regressions loud headless ───────────────
def _run_inline_stats_tests() -> None:
    rng = np.random.default_rng(0)

    # summarise: sane on a normal sample.
    s = pd.Series(rng.standard_normal(200))
    out = summarise(s, "uS")
    assert out["n"]["machine"] == 200
    assert abs(out["mean"]["machine"]) < 0.5
    assert out["pct_nan"]["machine"] < 1e-9

    # summarise: empty + all-NaN.
    out = summarise(pd.Series([float("nan")] * 5))
    assert out["pct_nan"]["machine"] == 100.0
    assert out["n_nan"]["machine"] == 5

    # KW on three groups with shifted means.
    groups = {
        "a": rng.standard_normal(40),
        "b": rng.standard_normal(40) + 1.5,
        "c": rng.standard_normal(40) - 1.5,
    }
    kw = kw_per_signal(groups)
    assert kw["status"]["machine"] == "ok"
    assert kw["p"]["machine"] < 1e-3

    # MWU pairwise + FDR: three groups → three comparisons.
    pw = mwu_pairwise_with_fdr(groups)
    assert len(pw) == 3
    assert all("q" in r for r in pw)

    # pearson: strong positive.
    x = np.linspace(0, 10, 100)
    y = 2 * x + rng.standard_normal(100) * 0.1
    pr = pearson_with_ci(x, y)
    assert pr["r"]["machine"] > 0.99

    # cliffs_delta: identical samples → δ=0.
    assert abs(cliffs_delta(np.array([1, 2, 3, 4]), np.array([1, 2, 3, 4]))) < 1e-9

    # chi2_uniform: balanced counts → high p.
    chi = chi2_uniform({"a": 10, "b": 10, "c": 10})
    assert chi["p"]["machine"] > 0.5

    # recovery_time: synthetic event with clean baseline + spike + return.
    fs = 4.0
    t = np.arange(0, 200, 1 / fs)
    x = np.full_like(t, 5.0)
    x[(t >= 60) & (t < 75)] = 12.0   # spike during event
    x[(t >= 75) & (t < 90)] = 7.0    # decay
    # After 90s should be back to ~5.
    rec = recovery_time(t, x, 60.0, 75.0, w_pre=30.0, w_post=120.0)
    assert rec["recovery_status"]["machine"] == "recovered", rec
    assert 0 <= rec["recovery_time_s"]["machine"] <= 30, rec

    # recovery_time: persistent elevation case.
    x2 = np.full_like(t, 5.0)
    x2[(t >= 60) & (t < 75)] = 12.0
    x2[t >= 75] = 12.0   # never returns
    rec2 = recovery_time(t, x2, 60.0, 75.0, w_pre=30.0, w_post=60.0)
    assert rec2["recovery_status"]["machine"] in ("elevated_persistent", "non_recovered", "oscillating"), rec2

    # sustained_shift: constant shift triggers significant MWU.
    ss_out = sustained_shift(t, x2, 75.0, 5.0, 0.5, late_window=(0.0, 60.0), event_start=60.0)
    assert ss_out["status"]["machine"] == "ok"
    assert ss_out["late_shift"]["machine"] > 5.0

    # baseline_drift: long stationary signal → no re-baseline.
    t_long = np.arange(0, 1800, 0.5)
    x_long = rng.standard_normal(t_long.size) * 0.1 + 5.0
    bd = baseline_drift(t_long, x_long, window_s=300.0)
    assert bd["n_rebaselines"]["machine"] == 0, bd

    # baseline_drift: shifted halfway → at least one re-baseline.
    x_shift = x_long.copy()
    x_shift[t_long >= 900] += 3.0
    bd2 = baseline_drift(t_long, x_shift, window_s=300.0)
    assert bd2["n_rebaselines"]["machine"] >= 1, bd2

    print("code-helpers-stats inline tests: OK")


_run_inline_stats_tests()
'''

# ───────────────────────────── 5. code-helpers-viz ─────────────────────
CODE_HELPERS_VIZ = r'''import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


def fig_timeline(combined_df: pd.DataFrame, events_df: pd.DataFrame,
                 uid: str, signals: list[str] | None = None) -> go.Figure:
    """Multi-signal timeline with emotion-coloured event spans + rangeslider."""
    if signals is None:
        signals = COMBINED_NUMERIC_SIGNALS
    n = len(signals)
    fig = make_subplots(
        rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.02,
        subplot_titles=signals,
    )
    t = combined_df["timestamp_s"].to_numpy()
    for i, sig in enumerate(signals):
        col = SIGNAL_COLUMN.get(sig, sig)
        if col not in combined_df.columns:
            continue
        y = combined_df[col].to_numpy()
        fig.add_trace(
            go.Scatter(x=t, y=y, mode="lines",
                       line=dict(width=1, color="#222"), name=sig,
                       showlegend=False),
            row=i + 1, col=1,
        )
    seen = set()
    for _, ev in events_df.iterrows():
        emo = ev["emotion"]
        col = EMOTION_COLORS.get(emo, "#999")
        for i in range(n):
            fig.add_vrect(x0=ev["start_s"], x1=ev["end_s"], row=i + 1, col=1,
                          fillcolor=col, opacity=0.18, line_width=0,
                          layer="below")
        # One legend entry per emotion via invisible scatter.
        if emo not in seen:
            seen.add(emo)
            fig.add_trace(
                go.Scatter(x=[None], y=[None], mode="markers",
                           marker=dict(size=10, color=col), name=emo,
                           showlegend=True),
                row=1, col=1,
            )
    fig.update_layout(
        title=f"Signal timeline — {uid}",
        height=120 + 120 * n,
        margin=dict(l=50, r=20, t=70, b=40),
        legend=dict(orientation="h", y=-0.08),
        xaxis=dict(rangeslider=dict(visible=True), title="elapsed time (s)"),
    )
    return fig


def fig_corr_heatmap(corr_pearson: pd.DataFrame,
                     corr_spearman: pd.DataFrame) -> go.Figure:
    """Side-by-side heatmaps of Pearson and Spearman correlation matrices."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Pearson", "Spearman"])
    for i, df in enumerate((corr_pearson, corr_spearman), start=1):
        z = df.values
        fig.add_trace(go.Heatmap(
            z=z, x=df.columns, y=df.index,
            colorscale="RdBu", zmin=-1, zmax=1,
            colorbar=dict(title="r", x=0.46 if i == 1 else 1.02),
            hovertemplate="%{y} × %{x} = %{z:.3f}<extra></extra>",
        ), row=1, col=i)
    fig.update_layout(title="Signal × Signal correlations",
                      height=440, margin=dict(l=80, r=80, t=70, b=40))
    return fig


def fig_box_violin(values_by_emotion: dict[str, np.ndarray], signal: str) -> go.Figure:
    """One panel per signal: box+violin distribution per emotion."""
    fig = go.Figure()
    for emo, arr in values_by_emotion.items():
        col = EMOTION_COLORS.get(emo, "#888")
        arr = np.asarray(arr, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            continue
        fig.add_trace(go.Violin(
            y=arr, name=emo, box_visible=True, meanline_visible=True,
            line=dict(color=col), fillcolor=col, opacity=0.55,
            hovertemplate=f"<b>{emo}</b><br>{signal}=%{{y:.3f}}<extra></extra>",
        ))
    fig.update_layout(title=f"{signal} distribution by emotion",
                      yaxis_title=signal,
                      height=420, margin=dict(l=60, r=20, t=60, b=80),
                      showlegend=False)
    return fig


def fig_kde(values_by_emotion: dict[str, np.ndarray], signal: str) -> go.Figure:
    """Histogram-overlay KDE-ish per emotion."""
    fig = go.Figure()
    for emo, arr in values_by_emotion.items():
        col = EMOTION_COLORS.get(emo, "#888")
        arr = np.asarray(arr, dtype=float)
        arr = arr[~np.isnan(arr)]
        if arr.size == 0:
            continue
        fig.add_trace(go.Histogram(
            x=arr, name=emo, histnorm="probability density",
            opacity=0.55, marker_color=col, nbinsx=40,
        ))
    fig.update_layout(title=f"{signal} density by emotion",
                      barmode="overlay", xaxis_title=signal,
                      yaxis_title="density",
                      height=420, margin=dict(l=60, r=20, t=60, b=60))
    return fig


def fig_pca(scores: np.ndarray, labels: list[str], explained: np.ndarray) -> go.Figure:
    """PCA 2D scatter coloured by emotion."""
    df = pd.DataFrame({"PC1": scores[:, 0], "PC2": scores[:, 1], "emotion": labels})
    fig = px.scatter(df, x="PC1", y="PC2", color="emotion",
                     color_discrete_map=EMOTION_COLORS,
                     hover_data=["emotion"])
    fig.update_layout(
        title=(f"PCA biplot — PC1: {explained[0]*100:.1f}%  "
               f"PC2: {explained[1]*100:.1f}%"),
        height=480, margin=dict(l=50, r=20, t=70, b=40),
    )
    return fig


def fig_tsne(emb: np.ndarray, labels: list[str], hover: list[str]) -> go.Figure:
    df = pd.DataFrame({"x": emb[:, 0], "y": emb[:, 1],
                       "emotion": labels, "info": hover})
    fig = px.scatter(df, x="x", y="y", color="emotion",
                     color_discrete_map=EMOTION_COLORS, hover_data=["info"])
    fig.update_layout(title="t-SNE on per-event window means",
                      height=520, margin=dict(l=50, r=20, t=70, b=40))
    return fig


def fig_sunburst(event_index: pd.DataFrame) -> go.Figure:
    if event_index.empty:
        return go.Figure().update_layout(title="Sunburst — (no events)")
    df = event_index.copy()
    df["category"] = df["emotion"].map(EMOTION_CATEGORY).fillna("other")
    fig = px.sunburst(
        df, path=["user_id", "category", "emotion"],
        color="emotion", color_discrete_map=EMOTION_COLORS,
    )
    fig.update_layout(title="user → category → emotion event counts",
                      height=520, margin=dict(l=20, r=20, t=70, b=20))
    return fig


def fig_sankey(transition_counts: dict[tuple[str, str], int]) -> go.Figure:
    if not transition_counts:
        return go.Figure().update_layout(title="Sankey — (no transitions)")
    nodes = sorted({n for pair in transition_counts for n in pair})
    idx = {n: i for i, n in enumerate(nodes)}
    src, tgt, val, color = [], [], [], []
    for (a, b), c in transition_counts.items():
        src.append(idx[a]); tgt.append(idx[b]); val.append(c)
        color.append(EMOTION_COLORS.get(a, "#888"))
    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, pad=15, thickness=18,
                  color=[EMOTION_COLORS.get(n, "#888") for n in nodes]),
        link=dict(source=src, target=tgt, value=val, color=color),
    ))
    fig.update_layout(title="Emotion transitions",
                      height=480, margin=dict(l=20, r=20, t=70, b=20))
    return fig


def fig_psd(freqs: np.ndarray, psd: np.ndarray, signal: str) -> go.Figure:
    fig = go.Figure(go.Scatter(x=freqs, y=psd, mode="lines",
                               line=dict(color="#222")))
    fig.update_layout(title=f"Welch PSD — {signal}",
                      xaxis_title="Hz", yaxis_title="power",
                      yaxis_type="log",
                      height=380, margin=dict(l=60, r=20, t=60, b=50))
    return fig


def fig_demographic_balance(observed: dict[str, dict[str, float]],
                            target: dict[str, dict[str, float]]) -> go.Figure:
    """Bar plot per demographic field: observed vs target proportions."""
    fields = list(observed.keys())
    fig = make_subplots(rows=len(fields), cols=1,
                        subplot_titles=fields, vertical_spacing=0.10)
    for i, field in enumerate(fields):
        cats = sorted(set(observed[field]) | set(target.get(field, {})))
        fig.add_trace(
            go.Bar(x=cats, y=[observed[field].get(c, 0.0) for c in cats],
                   name="observed", marker_color="#1f77b4"),
            row=i + 1, col=1,
        )
        fig.add_trace(
            go.Bar(x=cats, y=[target.get(field, {}).get(c, 0.0) for c in cats],
                   name="target", marker_color="#ff7f0e"),
            row=i + 1, col=1,
        )
    fig.update_layout(barmode="group", height=300 * len(fields),
                      margin=dict(l=60, r=20, t=60, b=40),
                      showlegend=True)
    return fig


def fig_health_gauge(uid: str, score: float, label: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        title=dict(text=f"{uid} — {label}"),
        gauge=dict(
            axis=dict(range=[0, 100]),
            bar=dict(color="#1f77b4"),
            steps=[
                dict(range=[0, 50],   color="#fde0dc"),
                dict(range=[50, 80],  color="#fff3cd"),
                dict(range=[80, 100], color="#d4edda"),
            ],
        ),
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def fig_recovery_cdf(recovery_df: pd.DataFrame, signal: str) -> go.Figure:
    """ECDF of recovery_time_s per emotion for one signal (§D5)."""
    fig = go.Figure()
    sub = recovery_df[recovery_df["signal"] == signal]
    sub = sub.dropna(subset=["recovery_time_s"])
    if sub.empty:
        return fig.update_layout(title=f"Recovery ECDF — {signal} (no data)")
    for emo, grp in sub.groupby("emotion"):
        col = EMOTION_COLORS.get(emo, "#888")
        sorted_t = np.sort(grp["recovery_time_s"].values)
        y = np.arange(1, sorted_t.size + 1) / sorted_t.size
        fig.add_trace(go.Scatter(
            x=sorted_t, y=y, mode="lines+markers",
            line=dict(color=col, width=2),
            marker=dict(size=6, color=col),
            name=emo,
            hovertemplate=f"<b>{emo}</b><br>t=%{{x:.1f}}s<br>P(recovered)=%{{y:.2f}}<extra></extra>",
        ))
    fig.update_layout(
        title=f"Post-event recovery ECDF — {signal}",
        xaxis_title="seconds after event_end",
        yaxis_title="P(recovered by t)",
        yaxis=dict(range=[0, 1.02]),
        height=420, margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def fig_baseline_drift_timeline(combined_df: pd.DataFrame,
                                drift_rows: list[dict],
                                uid: str, signal: str) -> go.Figure:
    """Per-user signal trace + vertical markers at each rebaseline_at_s."""
    col = SIGNAL_COLUMN.get(signal, signal)
    if col not in combined_df.columns:
        return go.Figure().update_layout(title=f"Drift timeline — {uid} / {signal} (n/a)")
    fig = go.Figure(go.Scatter(
        x=combined_df["timestamp_s"], y=combined_df[col],
        mode="lines", line=dict(color="#444", width=1), name=signal,
    ))
    for r in drift_rows:
        ts = r["rebaseline_at_s"]["machine"] if isinstance(r["rebaseline_at_s"], dict) else r["rebaseline_at_s"]
        fig.add_vline(x=ts, line=dict(color="#d62728", dash="dash", width=2))
    fig.update_layout(
        title=f"Baseline drift — {uid} / {signal} ({len(drift_rows)} re-baseline event(s))",
        xaxis_title="elapsed time (s)", yaxis_title=signal,
        height=320, margin=dict(l=60, r=20, t=60, b=50),
    )
    return fig


def fig_to_div(fig: go.Figure, *, full_html: bool = False) -> str:
    """Render a plotly figure to an HTML <div>; uses CDN for plotly.js."""
    return fig.to_html(include_plotlyjs="cdn" if full_html else False,
                       full_html=full_html, default_width="100%")


def fig_save_standalone(fig: go.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(fig.to_html(include_plotlyjs="cdn", full_html=True),
                   encoding="utf-8")
    os.replace(tmp, path)
'''

# ─────────────────────── 6. code-helpers-narrative ────────────────────
CODE_HELPERS_NARRATIVE = r'''def narrative_per_user(uid: str, demographics: dict, descriptive: dict,
                       bivariate: dict, recovery_summary: dict,
                       drift_summary: dict, n_events: int) -> str:
    parts = [f"**{uid}**"]
    if demographics:
        bits = []
        for k in ("age", "gender", "severity", "communication"):
            if k in demographics and demographics[k] is not None:
                bits.append(f"{demographics[k]}")
        if bits:
            parts.append("(" + ", ".join(bits) + ")")
    sentence = [" ".join(parts) + "."]
    sentence.append(f"{n_events} event(s) recorded.")
    # Pick the signal with the largest abs mean-shift if available.
    user_desc = descriptive.get("per_user", {}).get(uid, {})
    if user_desc:
        for sig in ("EDA", "BVP", "RR", "ST"):
            sd = user_desc.get(sig, {})
            if sd and sd.get("mean", {}).get("display"):
                sentence.append(f"{sig} mean {sd['mean']['display']}.")
                break
    # Recovery summary.
    rec_user = recovery_summary.get(uid, {})
    if rec_user:
        for sig in ("EDA", "BVP", "RR"):
            rs = rec_user.get(sig)
            if rs and rs.get("median_recovery_s") is not None:
                sentence.append(
                    f"Median {sig} recovery {rs['median_recovery_s']['display']}; "
                    f"{rs['n_non_recovered']['machine']} of {rs['n_total']['machine']} "
                    f"event(s) did not recover within window."
                )
                break
    # Baseline drift summary.
    drift_user = drift_summary.get(uid, {})
    if drift_user:
        for sig in ("EDA", "ST", "RR"):
            ds = drift_user.get(sig)
            if ds is not None:
                sentence.append(
                    f"{sig} stationarity horizon: {ds['mean_horizon_s']['display']} "
                    f"({ds['n_rebaselines']['machine']} re-baseline trigger(s))."
                )
                break
    return " ".join(sentence)


def narrative_per_emotion(emotion: str, n_events: int,
                          n_users: int, kw_results: dict,
                          recovery_emotion_summary: dict) -> str:
    parts = [f"**{emotion}**: {n_events} event(s) across {n_users} user(s)."]
    # Find the most-discriminating signal by KW eta_squared.
    best = None
    for sig, kw in kw_results.items():
        eta = kw.get("eta_squared", {}).get("machine")
        if eta is None or eta != eta:
            continue
        if best is None or eta > best[1]:
            best = (sig, eta, kw.get("p", {}).get("display", "—"))
    if best:
        sig, eta, p = best
        parts.append(f"Most discriminating signal: {sig} (KW η²={eta:.3f}, p={p}).")
    # Recovery summary for this emotion.
    rec = recovery_emotion_summary.get(emotion, {})
    for sig in ("EDA", "BVP", "RR"):
        rs = rec.get(sig)
        if rs and rs.get("median_recovery_s", {}).get("machine") is not None:
            parts.append(
                f"Median {sig} recovery: {rs['median_recovery_s']['display']}."
            )
            break
    return " ".join(parts)


def narrative_run(n_users: int, n_events: int, balance_chi: dict,
                  flags: list[dict], split_summary: dict | None) -> str:
    parts = [f"Run analysed with **{n_users} user(s)** and **{n_events} event(s)**."]
    if balance_chi.get("p", {}).get("machine") is not None:
        p = balance_chi["p"]["machine"]
        verdict = "balanced" if p > 0.05 else "imbalanced"
        parts.append(f"Label balance vs uniform: {verdict} (χ² p={balance_chi['p']['display']}).")
    n_err = sum(1 for f in flags if f.get("severity") == "error")
    n_warn = sum(1 for f in flags if f.get("severity") == "warn")
    if n_err > 0:
        parts.append(f"⚠️ **{n_err} error-level flag(s)** — review before proceeding to M6.")
    elif n_warn > 0:
        parts.append(f"{n_warn} warning(s) — see Quality Flags section.")
    else:
        parts.append("No quality issues detected — OK to proceed to M6.")
    if split_summary:
        parts.append(
            f"M4 split present ({split_summary.get('split_id', '?')}); "
            f"class balance comparison rendered in Quality Flags section."
        )
    return " ".join(parts)


def quality_flags(descriptive: dict, label_counts: dict[str, int],
                  recovery_summary: dict, n_users: int) -> list[dict]:
    """Generate info / warn / error flags. Each flag: {severity, code, message, action}."""
    flags: list[dict] = []
    # Per-signal NaN%.
    for uid, by_sig in descriptive.get("per_user", {}).items():
        for sig, st in by_sig.items():
            pct = st.get("pct_nan", {}).get("machine", 0.0)
            if pct >= 20:
                flags.append({
                    "severity": "error", "code": "high_nan",
                    "message": f"{uid}/{sig}: {pct:.1f}% NaN",
                    "action":  f"Re-run M1/M2 on {uid} or check sensor connection.",
                })
            elif pct >= 5:
                flags.append({
                    "severity": "warn", "code": "moderate_nan",
                    "message": f"{uid}/{sig}: {pct:.1f}% NaN",
                    "action":  f"Inspect {uid} timeline for sensor dropout.",
                })
    # Label imbalance: any emotion <50% of mean count is a warn; any 0-count emotion is info-only.
    if label_counts:
        counts = np.array(list(label_counts.values()), dtype=float)
        mean_c = counts.mean() if counts.size else 0.0
        for emo, c in label_counts.items():
            if mean_c > 0 and c < 0.5 * mean_c:
                flags.append({
                    "severity": "warn", "code": "underrepresented_emotion",
                    "message": f"Emotion '{emo}' has {int(c)} sample(s); mean across emotions is {mean_c:.1f}.",
                    "action":  f"Acquire more {emo} events via M1/M2.",
                })
    # Per-emotion recovery: many non-recovered events.
    for uid, by_sig in recovery_summary.items():
        for sig, rs in by_sig.items():
            if rs.get("n_total", {}).get("machine", 0) >= 3:
                non_rec = rs["n_non_recovered"]["machine"]
                tot = rs["n_total"]["machine"]
                if non_rec / max(tot, 1) >= 0.5:
                    flags.append({
                        "severity": "warn", "code": "poor_recovery",
                        "message": f"{uid}/{sig}: {non_rec}/{tot} events did not recover within W_post.",
                        "action":  "Check baseline window or extend W_post for this user.",
                    })
    if not flags:
        flags.append({
            "severity": "info", "code": "all_clear",
            "message": "No quality issues detected.",
            "action":  "OK to proceed to M6.",
        })
    return flags
'''

# ─────────────────────── 7. code-helpers-report ───────────────────────
CODE_HELPERS_REPORT = r'''import jinja2

REPORT_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>EDA report — {{ manifest.source_run }} / {{ manifest.eda_id }}</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
         color: #222; background: #fafafa; }
  #wrap { display: flex; }
  nav#toc { position: sticky; top: 0; align-self: flex-start; height: 100vh; overflow-y: auto;
            width: 260px; padding: 12px 16px; background: #f0f0f0; border-right: 1px solid #ddd;
            font-size: 13px; }
  nav#toc h2 { font-size: 13px; margin: 6px 0; color: #555; text-transform: uppercase; letter-spacing: 0.5px; }
  nav#toc ul { list-style: none; padding-left: 8px; margin: 0 0 12px 0; }
  nav#toc a { color: #1a4480; text-decoration: none; display: block; padding: 2px 0; }
  nav#toc a:hover { text-decoration: underline; }
  main { padding: 24px 32px; max-width: 1200px; flex: 1; }
  h1 { color: #1a4480; }
  h2 { color: #1a4480; border-bottom: 1px solid #ddd; padding-bottom: 4px; margin-top: 36px; }
  h3 { color: #333; margin-top: 24px; }
  .flag { padding: 8px 12px; margin: 6px 0; border-left: 4px solid; border-radius: 3px; }
  .flag-info  { border-color: #1a4480; background: #eef2fa; }
  .flag-warn  { border-color: #c08300; background: #fff7e0; }
  .flag-error { border-color: #a31515; background: #fdecea; }
  table { border-collapse: collapse; margin: 8px 0; font-size: 13px; }
  th, td { padding: 4px 10px; border-bottom: 1px solid #eee; text-align: left; }
  th { background: #f0f0f0; font-weight: 600; }
  .muted { color: #888; font-size: 12px; }
  .deep { border-top: 2px dashed #ddd; padding-top: 18px; margin-top: 28px; }
</style>
</head>
<body>
<div id="wrap">
<nav id="toc">
  <h2>contents</h2>
  <ul>
    <li><a href="#exec">Executive Summary</a></li>
    <li><a href="#run-info">Run Info</a></li>
    <li><a href="#sec-univariate">1. Univariate</a></li>
    <li><a href="#sec-bivariate">2. Bivariate</a></li>
    <li><a href="#sec-multivariate">3. Multivariate</a></li>
    <li><a href="#sec-temporal">4. Temporal</a></li>
    <li><a href="#sec-recovery">5. Recovery & Drift</a></li>
    <li><a href="#sec-users">6. Per-user deep dives</a>
      <ul>
        {% for uid in user_ids %}
        <li><a href="#user-{{ uid }}">{{ uid }}</a></li>
        {% endfor %}
      </ul>
    </li>
    <li><a href="#sec-emotions">7. Per-emotion deep dives</a>
      <ul>
        {% for emo in emotion_names %}
        <li><a href="#emotion-{{ emo }}">{{ emo }}</a></li>
        {% endfor %}
      </ul>
    </li>
    <li><a href="#sec-tests">8. Statistical tests</a></li>
    <li><a href="#sec-flags">9. Quality flags</a></li>
    <li><a href="#sec-appendix">Appendix</a></li>
  </ul>
</nav>
<main>
<h1>EDA report — {{ manifest.source_run }}</h1>
<p class="muted">EDA-id: {{ manifest.eda_id }} · created {{ manifest.created_at }} ·
   source_tag: {{ manifest.source_tag }}</p>

<section id="exec">
<h2>Executive Summary</h2>
<p>{{ narrative_run | safe }}</p>
</section>

<section id="run-info">
<h2>Run Info</h2>
<p><strong>Source run:</strong> {{ manifest.source_run }}<br>
<strong>Eligible users:</strong> {{ manifest.eligible_users | length }}<br>
<strong>Total events analysed:</strong> {{ n_events }}</p>
</section>

<section id="sec-univariate">
<h2>1. Univariate / Descriptive</h2>
<h3>Per-signal whole-run summary</h3>
{{ table_per_signal | safe }}
<h3>Label balance</h3>
{{ table_label_balance | safe }}
<h3>Demographic balance</h3>
{{ fig_demographic_balance | safe }}
{{ table_demographic_balance | safe }}
</section>

<section id="sec-bivariate">
<h2>2. Bivariate</h2>
<h3>Signal × signal correlations</h3>
{{ fig_corr_heatmap | safe }}
<h3>Signal × emotion (boxplots)</h3>
{% for sig, html in fig_box_violins.items() %}
  <h4>{{ sig }}</h4>
  {{ html | safe }}
{% endfor %}
<h3>Signal × emotion (KDE)</h3>
{% for sig, html in fig_kdes.items() %}
  <h4>{{ sig }}</h4>
  {{ html | safe }}
{% endfor %}
<h3>Emotion → emotion transitions</h3>
{{ fig_sankey | safe }}
</section>

<section id="sec-multivariate">
<h2>3. Multivariate</h2>
<h3>PCA</h3>
{{ fig_pca | safe }}
{% if fig_tsne %}
<h3>t-SNE</h3>
{{ fig_tsne | safe }}
{% endif %}
<h3>Sunburst — user → category → emotion</h3>
{{ fig_sunburst | safe }}
</section>

<section id="sec-temporal">
<h2>4. Temporal</h2>
<h3>Per-signal Welch PSD</h3>
{% for sig, html in fig_psds.items() %}
  <h4>{{ sig }}</h4>
  {{ html | safe }}
{% endfor %}
</section>

<section id="sec-recovery">
<h2>5. Post-event recovery & baseline drift</h2>
<h3>Recovery ECDF per signal</h3>
{% for sig, html in fig_recovery_cdfs.items() %}
  <h4>{{ sig }}</h4>
  {{ html | safe }}
{% endfor %}
<h3>Baseline drift summary</h3>
{{ table_drift_summary | safe }}
</section>

<section id="sec-users">
<h2>6. Per-user deep dives</h2>
{% for uid in user_ids %}
<div class="deep" id="user-{{ uid }}">
  <h3>{{ uid }}</h3>
  <p>{{ user_narratives[uid] | safe }}</p>
  {{ fig_health_gauges[uid] | safe }}
  {{ fig_timelines[uid] | safe }}
</div>
{% endfor %}
</section>

<section id="sec-emotions">
<h2>7. Per-emotion deep dives</h2>
{% for emo in emotion_names %}
<div class="deep" id="emotion-{{ emo }}">
  <h3>{{ emo }}</h3>
  <p>{{ emotion_narratives[emo] | safe }}</p>
</div>
{% endfor %}
</section>

<section id="sec-tests">
<h2>8. Statistical tests catalogue</h2>
{{ table_tests | safe }}
</section>

<section id="sec-flags">
<h2>9. Quality flags & recommended actions</h2>
{% for f in flags %}
<div class="flag flag-{{ f.severity }}">
  <strong>[{{ f.severity | upper }}] {{ f.code }}</strong>: {{ f.message }}
  <div class="muted">→ {{ f.action }}</div>
</div>
{% endfor %}
</section>

<section id="sec-appendix">
<h2>Appendix</h2>
<p class="muted">Generated by M5 v1 (notebook 05_M5_eda.ipynb).
Random seed: {{ manifest.seed }}.<br>
Package versions: {% for k, v in manifest.packages.items() %}{{ k }}={{ v }} · {% endfor %}</p>
</section>

</main>
</div>
</body>
</html>
"""

_jinja_env = jinja2.Environment(autoescape=False, undefined=jinja2.StrictUndefined)


def _df_to_html(df: pd.DataFrame, max_rows: int | None = 50) -> str:
    if df is None or len(df) == 0:
        return "<p class='muted'>(no data)</p>"
    if max_rows and len(df) > max_rows:
        df = df.head(max_rows)
    return df.to_html(index=False, classes="datatable", border=0,
                      float_format=lambda v: f"{v:.3f}")


def render_report(*, manifest: dict, narrative_run: str,
                  table_per_signal: str, table_label_balance: str,
                  table_demographic_balance: str, table_drift_summary: str,
                  table_tests: str,
                  fig_corr_heatmap: str, fig_box_violins: dict,
                  fig_kdes: dict, fig_sankey: str,
                  fig_pca: str, fig_tsne: str | None, fig_sunburst: str,
                  fig_demographic_balance: str,
                  fig_psds: dict, fig_recovery_cdfs: dict,
                  user_ids: list, user_narratives: dict,
                  fig_health_gauges: dict, fig_timelines: dict,
                  emotion_names: list, emotion_narratives: dict,
                  flags: list, n_events: int) -> str:
    template = _jinja_env.from_string(REPORT_TEMPLATE)
    return template.render(
        manifest=manifest,
        narrative_run=narrative_run,
        table_per_signal=table_per_signal,
        table_label_balance=table_label_balance,
        table_demographic_balance=table_demographic_balance,
        table_drift_summary=table_drift_summary,
        table_tests=table_tests,
        fig_corr_heatmap=fig_corr_heatmap,
        fig_box_violins=fig_box_violins,
        fig_kdes=fig_kdes,
        fig_sankey=fig_sankey,
        fig_pca=fig_pca,
        fig_tsne=fig_tsne,
        fig_sunburst=fig_sunburst,
        fig_demographic_balance=fig_demographic_balance,
        fig_psds=fig_psds,
        fig_recovery_cdfs=fig_recovery_cdfs,
        user_ids=user_ids,
        user_narratives=user_narratives,
        fig_health_gauges=fig_health_gauges,
        fig_timelines=fig_timelines,
        emotion_names=emotion_names,
        emotion_narratives=emotion_narratives,
        flags=flags,
        n_events=n_events,
    )
'''

# ───────────────────────────── 8. md-menu ──────────────────────────────
MD_MENU = """## 2. Researcher menu — pick a run, choose toggles, run

Two things the researcher decides:

1. **Which run** to analyse (by id, or auto-pick most recent annotated run).
2. **Whether to compute t-SNE** (on by default; toggle off for very small fixtures where t-SNE is uninformative).

Other knobs (recovery window sizes, drift sensitivity) are baked into sane defaults; they are exposed via the cell-2 module-level constants if you need to tweak them."""

# ───────────────────────────── 9. code-menu ────────────────────────────
CODE_MENU = '''import ipywidgets as widgets
from IPython.display import HTML, display, clear_output

_run_candidates = sorted(
    [p.name for p in RUNS_ROOT.iterdir()
     if p.is_dir() and p.name.startswith("RUN-")],
    reverse=True,
)

run_dd = widgets.Dropdown(
    options=_run_candidates or ["(no runs found)"],
    value=_run_candidates[0] if _run_candidates else "(no runs found)",
    description="Run:",
    layout=widgets.Layout(width="450px"),
)

seed_tx = widgets.IntText(value=DEFAULT_SEED, description="Seed:",
                          layout=widgets.Layout(width="200px"))

tsne_cb = widgets.Checkbox(value=True, description="Enable t-SNE (recommended)")
adv_box = widgets.VBox([tsne_cb])
adv_accordion = widgets.Accordion(children=[adv_box])
adv_accordion.set_title(0, "Advanced")
adv_accordion.selected_index = None

submit_btn = widgets.Button(description="Run M5", button_style="primary", icon="play")
skip_btn   = widgets.Button(description="Skip M5", button_style="warning", icon="forward")
menu_out   = widgets.Output()


def _on_submit(_):
    with menu_out:
        clear_output()
        try:
            global M5_MODE, M5_RUN_ID, M5_SEED, M5_ENABLE_TSNE
            M5_MODE = "run"
            M5_RUN_ID = run_dd.value
            M5_SEED = int(seed_tx.value)
            M5_ENABLE_TSNE = bool(tsne_cb.value)
            print(f"M5_RUN_ID = {M5_RUN_ID}")
            print(f"seed       = {M5_SEED}")
            print(f"tsne       = {M5_ENABLE_TSNE}")
        except Exception as e:
            print(f"error: {e}")


def _on_skip(_):
    with menu_out:
        clear_output()
        global M5_MODE
        M5_MODE = "skip"
        print("M5 skipped — pipeline will continue without an EDA report.")


submit_btn.on_click(_on_submit)
skip_btn.on_click(_on_skip)

display(
    run_dd, seed_tx, adv_accordion,
    widgets.HBox([submit_btn, skip_btn]),
    menu_out,
)
'''

# ────────────────────── 10. code-menu-fallback ─────────────────────────
CODE_MENU_FALLBACK = '''def _count_eligible_users_m5(run_path: Path) -> int:
    if not run_path.exists():
        return 0
    n = 0
    for ud in run_path.iterdir():
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        is_ann = False
        meta_p = ud / "metadata.json"
        if meta_p.exists():
            try:
                is_ann = bool(json.loads(meta_p.read_text()).get("is_annotated", False))
            except Exception:
                pass
        if not is_ann and (ud / "annotated" / "metadata.json").exists():
            is_ann = True
        has_comb = (ud / "annotated" / "combined.csv").exists() or (ud / "combined.csv").exists()
        if is_ann and has_comb:
            n += 1
    return n


if globals().get("M5_MODE") == "skip":
    M5_SKIPPED = True
    print("M5 skipped by researcher.")
elif globals().get("M5_MODE") is None:
    chosen = None
    for cand in _run_candidates:
        if _count_eligible_users_m5(RUNS_ROOT / cand) >= MIN_USERS_FOR_RUN:
            chosen = cand
            break
    if chosen is None:
        M5_SKIPPED = True
        print(
            f"M5 headless fallback: no run on disk has >= {MIN_USERS_FOR_RUN} "
            "eligible (annotated + combined.csv) user; skipping M5. "
            "Run M2 with --annotated then M3, or generate via M2 annotated mode."
        )
    else:
        M5_MODE = "run"
        M5_RUN_ID = chosen
        M5_SEED = DEFAULT_SEED
        M5_ENABLE_TSNE = True
        M5_SKIPPED = False
        print(f"M5 menu not submitted — headless fallback on {M5_RUN_ID}.")
else:
    M5_SKIPPED = False
    print(f"using M5_RUN_ID={M5_RUN_ID}")
'''

# ───────────────────────────── 11. code-load ───────────────────────────
CODE_LOAD = '''def _resolve_annotated_dir(user_folder: Path) -> Path:
    ann = user_folder / "annotated"
    if (ann / "combined.csv").exists():
        return ann
    return user_folder


if M5_SKIPPED:
    print("(code-load skipped — M5 not running.)")
    run_folder = None
    users = []
    participants_df = pd.DataFrame()
    events_df = pd.DataFrame()
    combined_by_user = {}
    split_manifest = None
else:
    run_folder = RUNS_ROOT / M5_RUN_ID
    if not run_folder.exists():
        raise FileNotFoundError(f"run folder not found: {run_folder}")

    # Participants table.
    pp = run_folder / "participants.csv"
    participants_df = pd.read_csv(pp) if pp.exists() else pd.DataFrame()

    # Events tables: prefer M3's events_m3.csv if present, else M2's events.csv.
    events_path = run_folder / "events_m3.csv"
    if not events_path.exists():
        events_path = run_folder / "events.csv"
    events_df = pd.read_csv(events_path) if events_path.exists() else pd.DataFrame()

    # Optional M4 split — read its top-level manifest if present.
    split_manifest = None
    splits_root = run_folder / "splits"
    if splits_root.exists():
        latest = sorted(splits_root.glob("SPLIT-*"))[-1] if list(splits_root.glob("SPLIT-*")) else None
        if latest:
            try:
                split_manifest = json.loads((latest / "manifest.json").read_text())
            except Exception:
                split_manifest = None

    users: list[dict] = []
    combined_by_user: dict[str, pd.DataFrame] = {}
    for user_folder in sorted(run_folder.iterdir()):
        if not user_folder.is_dir() or not user_folder.name.startswith("user_"):
            continue
        raw_meta_p = user_folder / "metadata.json"
        raw_meta = json.loads(raw_meta_p.read_text()) if raw_meta_p.exists() else {}
        ann_meta_p = user_folder / "annotated" / "metadata.json"
        is_annotated = bool(raw_meta.get("is_annotated", False)) or ann_meta_p.exists()

        src_dir = _resolve_annotated_dir(user_folder)
        combined_p = src_dir / "combined.csv"
        has_combined = combined_p.exists()
        duration_s = 0.0
        if has_combined:
            try:
                cdf = pd.read_csv(combined_p)
                duration_s = float(cdf["timestamp_s"].iloc[-1])
                combined_by_user[user_folder.name] = cdf
            except Exception:
                duration_s = 0.0

        users.append({
            "user_id":      user_folder.name,
            "user_folder":  user_folder,
            "source_dir":   src_dir,
            "is_annotated": is_annotated,
            "has_combined": has_combined,
            "duration_s":   duration_s,
            "demographics": raw_meta.get("demographics", {}),
        })

    print(f"run_folder: {run_folder}")
    print(f"users:      {len(users)}")
    print(f"events:     {len(events_df)}  (from {events_path.name if events_path.exists() else 'none'})")
    print(f"participants rows: {len(participants_df)}")
    if split_manifest:
        print(f"M4 split present: {split_manifest.get('split_id', '?')}")
'''

# ────────────────────── 12. md-eligibility ─────────────────────────────
MD_ELIGIBILITY = """## 3. Eligibility — annotated users with combined.csv

M5 needs at least one **annotated user** with a readable `combined.csv`. Users without labels are skipped (M3 hasn't been run on them) but the rest of the pipeline carries on.

If zero users are eligible, M5 sets the `M5_SKIPPED` sentinel and downstream cells no-op cleanly so the headless 5-notebook check stays green."""

# ────────────────────── 13. code-eligibility ───────────────────────────
CODE_ELIGIBILITY = '''if M5_SKIPPED:
    print("(code-eligibility skipped — M5 not running.)")
    eligible = []
else:
    eligible = [u for u in users if u["is_annotated"] and u["has_combined"]]
    skipped  = [u for u in users if not (u["is_annotated"] and u["has_combined"])]

    rows_html = []
    for u in eligible:
        rows_html.append(
            f"<tr><td>{u['user_id']}</td>"
            f"<td><span style='color:#0a0;font-weight:bold'>eligible</span></td>"
            f"<td>{u['duration_s']:.1f}s</td></tr>"
        )
    for u in skipped:
        reason = "not annotated" if not u["is_annotated"] else "no combined.csv"
        rows_html.append(
            f"<tr><td>{u['user_id']}</td>"
            f"<td><span style='color:#c60'>skipped — {reason}</span></td>"
            f"<td>{u['duration_s']:.1f}s</td></tr>"
        )

    display(HTML(
        "<table style='border-collapse:collapse'>"
        "<thead><tr style='background:#eee'>"
        "<th style='padding:4px 12px;text-align:left'>user_id</th>"
        "<th style='padding:4px 12px;text-align:left'>status</th>"
        "<th style='padding:4px 12px;text-align:left'>duration</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html) +
        "</tbody></table>"
    ))

    if len(eligible) < MIN_USERS_FOR_RUN:
        # Promote to skip cleanly — never error the headless check.
        M5_SKIPPED = True
        print(
            f"M5: only {len(eligible)} eligible user(s); needs >= {MIN_USERS_FOR_RUN}. "
            "Promoting to M5_SKIPPED."
        )
    else:
        print(f"{len(eligible)} eligible user(s); {len(skipped)} skipped.")
'''


def main_part1() -> list:
    """Return the cells we have so far. main() in part2 below appends the
    analysis cells then writes the notebook.
    """
    return [
        new_markdown_cell(MD_INTRO,            id="md-intro"),
        new_code_cell(CODE_SETUP,              id="code-setup"),
        new_markdown_cell(MD_DESIGN,           id="md-design"),
        new_code_cell(CODE_HELPERS_STATS,      id="code-helpers-stats"),
        new_code_cell(CODE_HELPERS_VIZ,        id="code-helpers-viz"),
        new_code_cell(CODE_HELPERS_NARRATIVE,  id="code-helpers-narrative"),
        new_code_cell(CODE_HELPERS_REPORT,     id="code-helpers-report"),
        new_markdown_cell(MD_MENU,             id="md-menu"),
        new_code_cell(CODE_MENU,               id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,      id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,               id="code-load"),
        new_markdown_cell(MD_ELIGIBILITY,      id="md-eligibility"),
        new_code_cell(CODE_ELIGIBILITY,        id="code-eligibility"),
    ]


# Part 2 cells (analysis + finalise + verify) are defined in
# _build_m5_notebook_part2.py to keep this file readable. main() wires both.
if __name__ == "__main__":
    raise RuntimeError(
        "Run _build_m5_notebook.py via main() in _build_m5_notebook_part2.py "
        "(it imports main_part1 from here)."
    )
