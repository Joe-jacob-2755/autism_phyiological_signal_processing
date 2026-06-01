# Plan — M7: Feature Engineering (Backfilled)

> **Backfill note:** M7 was built without a plan-mode plan. This document is reconstructed from `_build_m7_notebook.py` and `_test_m7_features.py`.

## Context

M7 is the second **transform** module and — critically — the **live-data contract** for the future real-time path. It reads preprocessed signals (or raw if M6 was skipped) and emits windowed feature vectors at two window sizes (15 s and 30 s, both at 5 s stride) plus a 3-min lookback → 1-min horizon multi-label sequence dataset. The single function `compute_features_window(window_data, cfg) -> dict[str, float]` is the contract that M11 (real-time simulation) will call on every streaming packet so training and live inference produce bit-identical features.

M7 also emits two fusion architectures off the same windowed data: **feature-level fusion (FLF)** — a single concatenated frame for one-model classifiers — and **decision-level fusion (DLF)** — one per-modality parquet so M8 can train per-modality classifiers and combine their probabilities downstream. Both are in the same FE-* output so M8 picks the architecture without re-running M7.

## Inputs

Any run with preprocessed overlay (M6) or raw signals (M2 / M4):

- `RUN-*/user_<uid>/preprocessed/{EDA,BVP,IBI,ST,ACC,RR,combined}.csv` (preferred), OR
- `RUN-*/user_<uid>/{EDA,BVP,IBI,ST,ACC,RR,combined}.csv` (raw fallback).
- `RUN-*/splits/SPLIT-*/manifest.json` (optional) — when present, drives the `partition` column; otherwise M7 falls back to seeded 80/20 by user.

Headless fallback skips cleanly with `M7_SKIPPED = True` if no eligible run is found.

## Outputs

```
<run>/user_<uid>/features/FE-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                  # source_tag="m7_v1", source_run, seed, lookback_s, horizon_s, eda_decomposition, per-window summary
  features_15s.parquet           # 100+ feature columns + timestamp + partition + emotion label
  features_30s.parquet
  feature_dict.csv               # name, signal, family, modality, live_safe (used by M10's modality rollup)
  feature_report.html            # primary deliverable
  selection/
    importance_<W>s.csv          # MI + RF importance per feature
    correlation_matrix_<W>s.csv  drop_redundant_<W>s.csv
    selected_features_<W>s.json  # {selected: [...], dropped: {...}}
    feature_decisions_<W>s.csv   # one row per numeric feature: status, reason, detail, mi, rf, combined, mi_rank, rf_rank, corr_partner, abs_corr
  fusion/
    feature_level_<W>s.parquet                     # FLF (single concatenated frame)
    decision_level_inputs_<W>s/<modality>.parquet  # DLF (one per modality)
  sequence_3min/
    sequences_<W>s.npz           # X (n, T, F), y_next1min (n, 13), uid, t_anchor, partition
  qc.json
  figures/*.html
```

## Decisions baked in

1. **PSD loud-fail below 60 s.** HRV LF / HF / VLF / LF_HF / total_power and RR PSD require ≥ 60 s of context. For 15 s and 30 s windows these columns are entirely NaN with `psd_reason="insufficient_data_for_psd"`. Identical behaviour in training and live so the live path can never quietly emit junk PSD values.
2. **Live-data contract: `compute_features_window(window_data, cfg) -> dict[str, float]`.** Returns a NaN-filled dict of full schema shape on NaN-only input, never raises. Schema-stability inline self-test asserts the same keys across calls. M10 (live) calls this function unchanged.
3. **Dual windows in one run.** Both 15 s and 30 s features in the same FE-* folder so M8 picks the fusion architecture (FLF / DLF) and window size flexibly.
4. **Fixed 5 s stride.** Trade-off between sample density and compute; downstream M8 and M11 are designed around it.
5. **3-min lookback, 1-min horizon, multi-label.** Sequence builder produces `X.shape == (n, T, F)` where `T = 180/W` (12 for 15 s, 6 for 30 s) and `y_next1min.shape == (n, 13)` — Bernoulli per emotion. M8b and M10 both consume this.
6. **Feature selection with full audit trail.** Variance filter → correlation filter → MI + RF importance → top-k combined ranking. Every accept / reject is recorded in `feature_decisions_<W>s.csv` with `status`, `reason`, `detail`, `mi`, `rf`, `combined`, ranks, and the redundant partner when applicable.
7. **`feature_dict.csv` keys the modality rollup.** Columns `name, signal, family, modality, live_safe` — M10 reads this to bucket SHAP attributions by physiological modality (the headline interpretability metric).
8. **Partition propagation.** When M4's SPLIT manifest is present, M7 inherits the test-user list verbatim; otherwise it does a seeded 80/20 split per user. Either way, every parquet row carries `partition ∈ {train, val, test}`.
9. **Numeric-only filter on selection.** String metadata columns (e.g. `psd_reason`) are skipped by the selection pipeline so they don't break MI / RF.

## Notebook cell layout (~28 cells)

| Section | Cells |
|---------|-------|
| Setup / per-modality helpers | `code-setup`, `code-helpers-features-eda` (LP/HP decompose, SCR peaks, SCL slope, PSD), `code-helpers-features-hr` (HR / RMSSD / Welch LF/HF — loud-fails < 60 s), `code-helpers-features-st-acc-rr` (ST + ACC + RR; RR PSD loud-fail), `code-helpers-features-cross` (multi-signal features) |
| Windowing / aggregation | `code-helpers-windowing` (`iter_windows` inclusive + exclusive end + `majority_label` self-tests), `code-helpers-aggregate` (`compute_features_window` schema-stability self-test) |
| Selection / sequence / fusion | `code-helpers-selection` (variance/corr/MI/RF on synthetic 10-feature dataset), `code-helpers-sequence` (3-min × 1-min multi-label shapes), `code-helpers-fusion` (FLF + DLF builders) |
| Viz / report | `code-helpers-viz`, `code-helpers-report` (jinja2) |
| Menu | `code-menu`, `code-menu-fallback` |
| Pipeline | `code-load`, `code-eligibility`, `code-extract`, `code-select`, `code-fusion`, `code-sequence`, `code-finalise` (`run_m7(...)`, atomic write), `code-verify` |

## Verification

**E2E test** — [`_test_m7_features.py`](../backend/notebooks/_test_m7_features.py):

- Clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M7FIX`.
- **Runs M6 programmatically first** via nbclient with a `code-test-override` pinning `M6_RUN_ID=<fixture>` so the fixture has the `preprocessed/` overlay M7 needs.
- Injects M7 override forcing `M7_RUN_ID=<fixture>`, `M7_WINDOWS=[15, 30]`, `M7_STRIDE_S=5`, `M7_LOOKBACK_S=180`, `M7_HORIZON_S=60`, `M7_EDA_METHOD="lp_hp"`, `M7_SEED=42`.
- Asserts: every user's `features/FE-*/{manifest.json, features_15s.parquet, features_30s.parquet, feature_dict.csv, qc.json, feature_report.html}` exists + non-empty; per-window `selection/{selected_features,importance,correlation_matrix}_<W>s.*`, `fusion/feature_level_<W>s.parquet`, `fusion/decision_level_inputs_<W>s/<modality>.parquet`, `sequence_3min/sequences_<W>s.npz` all exist; manifest has `source_tag=="m7_v1"`, `source_run==<fixture>`, `seed==42`, lookback/horizon/eda_decomposition fields, and a per-window summary listing both 15 s and 30 s; both features parquets have ≥ 1 row; **every HRV PSD column is entirely NaN for 15 s windows** (loud-fail below `PSD_MIN_WINDOW_S = 60` s); `selected_features_<W>s.json` has a non-empty `selected` list; `sequences_15s.npz` carries `X.shape == (n, 12, n_features)` and `y_next1min.shape == (n, 13)`; `sequences_30s.npz` carries `X.shape[1] == 6`; `feature_report.html` > 50 KB; `feature_dict.csv` has the `{name, signal, family}` columns.
- **Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

## Downstream consumers

- **M8a classification** reads either `fusion/feature_level_<W>s.parquet` (FLF) or `fusion/decision_level_inputs_<W>s/<modality>.parquet` (DLF) — both shapes are emitted in the same M7 run so M8a picks the fusion architecture.
- **M8b sequence prediction** reads `sequence_3min/sequences_<W>s.npz` for the 3-min-lookback → 1-min-horizon multi-label head.
- **M9 / M9b / M10** re-read the fusion parquets and `sequences_<W>s.npz` directly when re-running inference for evaluation, calibration, and post-hoc XAI.
- **M11 (planned)** re-uses `compute_features_window` verbatim on streaming packets.

## Out of scope

- **Wavelet / multi-resolution decomposition.** Fixed-window features only.
- **Domain adaptation across devices.** M7 assumes a single device family (Empatica E4 / equivalents); cross-device calibration is future work.
- **Real-time feature streaming.** M11's job — but reuses `compute_features_window`, so the math is settled here.
- **Ensemble feature selection beyond variance / corr / MI / RF.** L1, group lasso, etc. — research-grade, not currently in scope.
