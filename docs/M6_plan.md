# Plan — M6: Preprocessing (Backfilled)

> **Backfill note:** M6 was built without a plan-mode plan. This document is reconstructed from `_build_m6_notebook.py` and `_test_m6_preprocessing.py`.

## Context

M6 is the first **transform** module: it produces a per-user `preprocessed/` overlay with cleaned per-signal CSVs (range-masked, Hampel-de-spiked, filtered/smoothed, gap-interpolated), a regenerated 64 Hz `combined.csv`, a QC manifest with per-signal counts, an HTML audit report, standalone before/after figures, and a `flagged_segments.csv` log of every gap longer than the per-signal `MAX_GAP_S` threshold.

**Standardisation / normalisation is explicitly out of scope for M6** — it happens after feature extraction (M7 windows → M8 per-fold standardiser) so signal-level magnitudes survive M5 audits and physiological-plausibility checks at M5 time.

## Inputs

Any run with per-user `{EDA,BVP,IBI,ST,ACC,RR,combined}.csv` (raw or annotated). M6 prefers M3's `annotated/combined.csv` when present.

Headless fallback scans for a run with `>= 1` user carrying all six per-signal CSVs; otherwise sets `M6_SKIPPED = True` and downstream cells become no-ops.

## Outputs

```
<run>/user_<uid>/preprocessed/
  EDA.csv  BVP.csv  IBI.csv  ST.csv  ACC.csv  RR.csv
  combined.csv                  # regenerated at 64 Hz from cleaned per-signal frames
  metadata.json                 # source_tag="m6_v1", source_run, per-signal qc {n_masked, n_interpolated, n_dropout, max_gap_s}
  qc_report.html                # primary deliverable (~1 MB per user)
  tables/
    qc_summary.csv              # one row per signal
    flagged_segments.csv        # one row per gap > MAX_GAP_S[signal]
  figures/
    *.html                      # before/after standalone interactive plots
```

## Decisions baked in

1. **Mask + interpolate, never silently clip.** Range-violators (per `SIGNAL_SPECS`) become NaN; Hampel outliers become NaN; gaps shorter than `MAX_GAP_S[signal]` are linearly interpolated; longer gaps stay NaN and are recorded as `dropout` rows in `flagged_segments.csv`. Honours V3 principle 3 "fail loudly on physiological implausibility — never clamp and continue silently".
2. **Hampel flat-baseline guard.** When MAD == 0 in a window (constant region), 0-MAD is replaced with the smallest positive float so any non-zero deviation still triggers. Otherwise an obvious spike sitting on a flat baseline silently passes through.
3. **Per-signal gap thresholds (`MAX_GAP_S`).** EDA / ST / RR = 5 s; BVP / ACC = 10 s; IBI = 30 s (event-based, more forgiving). Asymmetric thresholds reflect the differential clinical cost of interpolating each modality.
4. **Filtering config per signal.** EDA / ST (4 Hz) → 2 Hz Butterworth low-pass. BVP (64 Hz) → 0.5–5 Hz bandpass. ACC → 3rd-order Savitzky–Golay. RR (1 Hz) → minimal smoothing.
5. **IBI ectopic-beat detection.** Beats outside 300–1500 ms are masked; `±50 %` deviations from local median flagged. Re-derivation from BVP is out of scope.
6. **Regenerated `combined.csv`** uses the same forward-fill resampling as M1, preserving row count from the source `combined.csv`.
7. **Non-destructive overlay.** `preprocessed/` lives alongside the user's raw CSVs; the originals are never mutated.
8. **Atomic writes** for every CSV / JSON / HTML; sentinel-guarded headless fallback; auto-numbered IDs (per-user `preprocessed/` is not auto-numbered — the per-user folder is the contract identifier).
9. **Pure-function `run_m6(...)` core** in `code-finalise`; e2e test calls the function directly.

## Notebook cell layout

| #  | Cell ID                  | Purpose                                                                              |
|----|--------------------------|--------------------------------------------------------------------------------------|
|  1 | `code-setup`             | Imports + RUNS_ROOT + `SIGNAL_SPECS` + `MAX_GAP_S` + `MOTION_THRESHOLD_G`            |
|  3 | `code-helpers-clean`     | Range mask / Hampel / Butterworth / Savgol / interp / ectopic / motion / ACC magnitude + inline self-tests |
|  4 | `code-helpers-pipeline`  | Apply filters in order per signal                                                    |
|  5 | `code-helpers-combine`   | Regenerate 64 Hz combined frame from cleaned per-signal CSVs                         |
|  6 | `code-helpers-viz`       | Before/after plots per signal                                                        |
|  7 | `code-helpers-report`    | jinja2 QC template                                                                   |
|  9 | `code-menu`              | Run picker, signal toggles, Hampel / motion threshold knobs                          |
| 10 | `code-menu-fallback`     | Defaults or `M6_SKIPPED`                                                             |
| 11 | `code-load`              | Reads run                                                                            |
| 13 | `code-eligibility`       | Checks ≥ 1 user                                                                      |
| 15 | `code-clean`             | Applies pipeline per user                                                            |
| 17 | `code-qc`                | Summarises flagged segments, writes report                                           |
| 19 | `code-finalise`          | `run_m6(...)`, atomic manifest + CSV write                                           |
| 20 | `code-verify`            | Re-reads every `preprocessed/metadata.json` + 11 expected files per user             |

## Verification

**E2E test** — [`_test_m6_preprocessing.py`](../backend/notebooks/_test_m6_preprocessing.py):

- Clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M6FIX` and **injects synthetic corruption** (M2 emits clean signals, so without injection the cleaning branches never fire):
  - 3 NaN gaps (1 s / 5 s / 15 s) into `EDA.csv`
  - 5 spike outliers (10 × local MAD) into `BVP.csv`
  - 1 out-of-spec sample (`ACC_X_g = 4.5`) into `ACC.csv`
  - 2 out-of-range beats (250 ms, 1700 ms) + 1 in-range +50 % ectopic into `IBI.csv`
- Injects `code-test-override` after `code-menu` forcing `M6_MODE="run"`, `M6_RUN_ID=<fixture>`, `M6_SEED=42`, `M6_HAMPEL=True`, `M6_MOTION_G=MOTION_THRESHOLD_G`.
- Asserts: every user's `preprocessed/{EDA,BVP,IBI,ST,ACC,RR,combined}.csv` + `metadata.json` + `qc_report.html` + `tables/{qc_summary,flagged_segments}.csv` exists + non-empty; manifest has `source_tag=="m6_v1"`, `source_run==<fixture>`, and a `qc` block per signal; corrupted signals (`EDA`, `BVP`, `ACC`, `IBI`) all show `n_masked > 0`; `flagged_segments.csv` has at least one `EDA dropout` row (the 15 s gap exceeds `MAX_GAP_S["EDA"] = 5`); `qc_report.html` > 20 KB (actual ~1 MB); `qc_summary.csv` has one row per signal; regenerated `combined.csv` row count == source `combined.csv` row count; every `figures/*.html` non-empty.
- **Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

## Out of scope

- **Standardisation / normalisation.** Deferred to M7 windows → M8 per-fold scaler so signal-level magnitudes survive M5.
- **Adaptive filtering.** Non-stationary spectral analysis, time-varying filter coefficients — fixed config only.
- **IBI re-inference from BVP.** M6 cleans the on-disk IBI series; deriving IBI from BVP peaks is M7 / M11 work.
- **Real-time online cleaning.** M6 batch-cleans whole runs; streaming cleaner with bounded latency is M11 territory.
