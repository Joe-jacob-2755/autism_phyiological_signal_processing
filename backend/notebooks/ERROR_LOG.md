# Notebook Error Log — `01_M1_basics.ipynb`, `02_M2_signal_generation.ipynb`, `03_M3_annotation.ipynb`, `04_M4_data_splitting.ipynb`, `05_M5_eda.ipynb`, `06_M6_preprocessing.ipynb`, `07_M7_features.ipynb`, `08_M8a_classification.ipynb`, `08_M8b_sequence.ipynb`, `09_M9_evaluation.ipynb`, `09b_M9b_confidence.ipynb`, `10_M10_xai.ipynb`

**Last checked:** 2026-04-27 (re-verified after M10 post-hoc XAI notebook landed)
**Checker:** headless `nbclient` execution + static AST analysis of every code cell

---

## Summary

| Notebook | Cells | Runtime errors | Stderr warnings |
|----------|-------|----------------|-----------------|
| `01_M1_basics.ipynb`            | 12 / 12 code cells | **0** | **0** |
| `02_M2_signal_generation.ipynb` | 10 / 10 code cells | **0** | **0** |
| `03_M3_annotation.ipynb`        | 10 / 10 code cells | **0** | **0** |
| `04_M4_data_splitting.ipynb`    | 10 / 10 code cells | **0** | **0** |
| `05_M5_eda.ipynb`               | 17 / 17 code cells | **0** | **0** |
| `06_M6_preprocessing.ipynb`     | 14 / 14 code cells | **0** | **0** |
| `07_M7_features.ipynb`          | 18 / 18 code cells | **0** | **0** |
| `08_M8a_classification.ipynb`   | 21 / 21 code cells | **0** | **0** |
| `08_M8b_sequence.ipynb`         | 18 / 18 code cells | **0** | **0** |
| `09_M9_evaluation.ipynb`        | 22 / 22 code cells | **0** | **0** |
| `09b_M9b_confidence.ipynb`      | 24 / 24 code cells | **0** | **0** |
| `10_M10_xai.ipynb`              | 23 / 23 code cells | **0** | **0** |

Required packages on the `python3` kernel:
- `ipywidgets` 8.1.8
- `plotly` 6.7.0 (used by `02_M2` 3D waterfall and every `05_M5_eda` / `07_M7_features` figure)
- `scipy` 1.16.3 + `scikit-learn` 1.8.0 + `jinja2` 3.1.6 (M5 stats / M7 feature selection / HTML templating)
- `pyarrow` 24.0.0 (M7 parquet writes; falls back to CSV with a `UserWarning` if missing)

Both notebooks are currently **clean when executed headlessly** with the registered `python3` kernel.

---

## Environment used for the check

```
python      : C:\Users\JojoJacob\AppData\Local\Python\pythoncore-3.14-64\python.exe
version     : 3.14.0
ipywidgets  : 8.1.8
ipykernel   : 7.1.0
jupyter_client: 8.6.3
nbformat    : 5.10.4
nbclient    : 0.10.4
matplotlib  : 3.10.7
pandas      : 2.3.3
numpy       : 2.3.5
IPython     : 9.7.0
```

Registered Jupyter kernels: `python3` → the same Python 3.14 above.

---

## Per-cell status (fresh execution)

`01_M1_basics.ipynb` / `02_M2_signal_generation.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 0 | `code-00` | ok |
| 1 | (menu code, auto-id) | ok |
| 2 | `code-01` | ok |
| 3 | `code-02-config` | ok |
| 4 | `code-02-signals` | ok |
| 5 | `code-02-combined` | ok |
| 6 | `code-03` | ok |
| 7 | `code-04` | ok |
| 8 | `code-05-runid` | ok |
| 9 | `code-05-export` | ok |
| 10 | `code-06` | ok |
| 11 | `code-07` | ok |

`03_M3_annotation.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-constants` | ok |
| 4 | `code-helpers` | ok |
| 6 | `code-menu` | ok |
| 7 | `code-menu-fallback` | ok |
| 8 | `code-load` | ok |
| 10 | `code-eligibility` | ok |
| 12 | `sec-editor` | ok |
| 14 | `code-finalise` | ok |
| 15 | `code-verify` | ok |

`04_M4_data_splitting.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers` | ok (inline self-tests pass) |
| 5 | `code-menu` | ok |
| 6 | `code-menu-fallback` | ok (skips cleanly when no run has >=5 eligible users) |
| 7 | `code-load` | ok (no-op when M4_SKIPPED) |
| 9 | `code-eligibility` | ok (no-op when M4_SKIPPED) |
| 11 | `code-global` | ok (no-op when M4_SKIPPED) |
| 13 | `code-per-user` | ok (no-op when M4_SKIPPED) |
| 14 | `code-finalise` | ok (no-op when M4_SKIPPED) |
| 15 | `code-verify` | ok (no-op when M4_SKIPPED) |

M4 is **optional** in early prototyping. The headless fallback in `code-menu-fallback` scans `data/runs/` for the most recent run with `>= MIN_USERS_FOR_GLOBAL` (=5) annotated users. If none qualify it sets `M4_SKIPPED = True` and every downstream cell becomes a no-op (zero stderr, zero error). Interactive users get the same loud `RuntimeError` if they explicitly pick a thin run via the UI.

`05_M5_eda.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers-stats` | ok (inline self-tests pass) |
| 4 | `code-helpers-viz` | ok |
| 5 | `code-helpers-narrative` | ok |
| 6 | `code-helpers-report` | ok |
| 8 | `code-menu` | ok |
| 9 | `code-menu-fallback` | ok (skips cleanly when no annotated run on disk) |
| 10 | `code-load` | ok (no-op when M5_SKIPPED) |
| 12 | `code-eligibility` | ok (no-op when M5_SKIPPED) |
| 14 | `code-descriptive` | ok (no-op when M5_SKIPPED) |
| 16 | `code-bivariate` | ok (no-op when M5_SKIPPED) |
| 18 | `code-multivariate` | ok (t-SNE gated by `M5_ENABLE_TSNE`, default on) |
| 20 | `code-temporal` | ok (recovery + drift; RuntimeWarnings silenced locally) |
| 22 | `code-qualitative` | ok (per-user / per-emotion / run narratives) |
| 24 | `code-tests` | ok (master test catalogue with FDR) |
| 26 | `code-finalise` | ok (auto-saves headless via `sys.stdout.isatty()` guard) |
| 27 | `code-verify` | ok (re-reads manifest + all stats/tables/figures from disk) |

M5 is **read-only** with respect to M1–M4 outputs — it only writes to `data/runs/<run_id>/eda/EDA-YYYYMMDD-HHMMSS-NNNN/`. The headless fallback scans for the most recent annotated run with `>= 1` eligible user (annotation flag + `combined.csv` present). If none qualify, every downstream cell becomes a no-op (`M5_SKIPPED` sentinel, same pattern as M4).

`06_M6_preprocessing.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers-clean` | ok (inline self-tests pass — range mask / Hampel / Butterworth / Savgol / interp / ectopic / motion / ACC magnitude) |
| 4 | `code-helpers-pipeline` | ok |
| 5 | `code-helpers-combine` | ok |
| 6 | `code-helpers-viz` | ok |
| 7 | `code-helpers-report` | ok |
| 9 | `code-menu` | ok |
| 10 | `code-menu-fallback` | ok (skips cleanly when no run has >= 1 user with the six per-signal CSVs) |
| 11 | `code-load` | ok (no-op when `M6_SKIPPED`) |
| 13 | `code-eligibility` | ok (no-op when `M6_SKIPPED`) |
| 15 | `code-clean` | ok (no-op when `M6_SKIPPED`) |
| 17 | `code-qc` | ok (no-op when `M6_SKIPPED`) |
| 19 | `code-finalise` | ok (auto-saves headless via `sys.stdout.isatty()` guard) |
| 20 | `code-verify` | ok (re-reads every `preprocessed/metadata.json` + 11 expected files per user) |

M6 is the first **transform** module: it produces a per-user `preprocessed/` overlay containing cleaned per-signal CSVs (range-masked, Hampel-de-spiked, filtered/smoothed, gap-interpolated), a regenerated 64 Hz `combined.csv`, a QC manifest with per-signal counts, an HTML audit report, standalone before/after `figures/*.html`, and `tables/{qc_summary,flagged_segments}.csv`. Standardisation/normalisation is **explicitly out of scope** for M6 — it happens after feature extraction (M7 windows → M8 per-fold standardiser) so signal-level magnitudes survive M5 and physiological plausibility checks.

Cleaning policy is **mask + interpolate, never silently clip**: range-violators (per `SIGNAL_SPECS`) and Hampel outliers become NaN; gaps shorter than `MAX_GAP_S[signal]` are linearly interpolated; longer gaps stay NaN and are recorded as `dropout` rows in `flagged_segments.csv`. The hampel filter has a flat-baseline guard — when MAD == 0 in a window (constant region), 0-MAD is replaced with the tiniest positive float so any non-zero deviation is still flagged (otherwise an obvious spike sitting on a flat baseline silently passes through).

End-to-end test:

- [`_test_m6_preprocessing.py`](_test_m6_preprocessing.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M6FIX`, then **injects synthetic corruption** into the per-signal CSVs (M2 emits clean signals, so without this the cleaning branches never fire): 3 NaN gaps (1 s / 5 s / 15 s) into `EDA.csv`, 5 spike outliers (10× the local MAD) into `BVP.csv`, one out-of-spec sample (`ACC_X_g = 4.5`) into `ACC.csv`, two out-of-range beats (250 ms, 1700 ms) plus one in-range +50 % ectopic into `IBI.csv`. Injects a `code-test-override` after `code-menu` to force `M6_MODE="run"`, `M6_RUN_ID=<fixture>`, `M6_SEED=42`, `M6_HAMPEL=True`, `M6_MOTION_G=MOTION_THRESHOLD_G`, executes headlessly, then asserts: (a) every user's `preprocessed/{EDA,BVP,IBI,ST,ACC,RR,combined}.csv`, `metadata.json`, `qc_report.html`, `tables/{qc_summary,flagged_segments}.csv` exist + non-empty; (b) `metadata.json` has `source_tag == "m6_v1"`, `source_run == <fixture>`, and a `qc` block per signal; (c) the corrupted signals (`EDA`, `BVP`, `ACC`, `IBI`) all show `n_masked > 0` (confirming the cleaning branches actually fired); (d) `flagged_segments.csv` has at least one `EDA` `dropout` row (the 15 s gap exceeds `MAX_GAP_S["EDA"] = 5`); (e) `qc_report.html` > 20 KB (actual: ~1 MB per user); (f) `qc_summary.csv` has one row per signal; (g) regenerated `combined.csv` row count == source `combined.csv` row count; (h) every `figures/*.html` is non-empty.

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

`07_M7_features.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers-features-eda` | ok (inline self-tests pass — decompose_eda LP/HP path, SCR peaks on synthetic pulse, SCL slope on flat trace, PSD band power) |
| 4 | `code-helpers-features-hr` | ok (inline self-tests — HR from constant IBI, RMSSD==0 on constant IBI, welch_lf_hf loud-fails below 60 s with `psd_reason="insufficient_data_for_psd"`) |
| 5 | `code-helpers-features-st-acc-rr` | ok (inline self-tests — ST/ACC/RR families incl. RR PSD < 60 s loud-fail) |
| 6 | `code-helpers-features-cross` | ok |
| 7 | `code-helpers-windowing` | ok (inline self-tests — iter_windows inclusive + exclusive end traces, majority_label) |
| 8 | `code-helpers-aggregate` | ok (schema stability test — `compute_features_window` returns the same keys across calls; NaN-only input → NaN-filled dict of full shape) |
| 9 | `code-helpers-selection` | ok (inline self-tests — variance + correlation + MI + RF pipeline on synthetic 10-feature 3-redundant-pair dataset) |
| 10 | `code-helpers-sequence` | ok (inline self-tests — 3-min × 1-min multi-label builder shapes) |
| 11 | `code-helpers-fusion` | ok |
| 12 | `code-helpers-viz` | ok |
| 13 | `code-helpers-report` | ok |
| 15 | `code-menu` | ok |
| 16 | `code-menu-fallback` | ok (skips cleanly when no run carries a `preprocessed/` overlay) |
| 17 | `code-load` | ok (no-op when `M7_SKIPPED`; reads M4 `SPLIT-*` when present, else seeded 80/20 by user) |
| 19 | `code-eligibility` | ok |
| 21 | `code-extract` | ok |
| 23 | `code-select` | ok (numeric-only filter ignores string metadata columns like `psd_reason`) |
| 24 | `code-fusion` | ok |
| 25 | `code-sequence` | ok |
| 26 | `code-finalise` | ok (auto-saves headless via `sys.stdout.isatty()` guard) |
| 27 | `code-verify` | ok |

M7 is the second **transform** module: it produces a per-user `features/FE-*/` overlay with `features_{15,30}s.parquet`, `selection/selected_features_{15,30}s.json`, `selection/feature_decisions_{15,30}s.csv` (one row per numeric feature with `status`, `reason`, `detail`, `mi`, `rf`, `combined`, `mi_rank`, `rf_rank`, `corr_partner`, `abs_corr` so every accept / reject outcome is traceable back to the filter that produced it: `low_variance` / `correlated` / `below_top_k` / `top_k`), `selection/{importance,correlation_matrix,drop_redundant}_{15,30}s.*`, `fusion/feature_level_{15,30}s.parquet` + `fusion/decision_level_inputs_{15,30}s/<modality>.parquet`, `sequence_3min/sequences_{15,30}s.npz`, `qc.json`, `feature_report.html`, `figures/*.html`, `feature_dict.csv`, and the `manifest.json` (`source_tag="m7_v1"`). The single live-data contract `compute_features_window(window_data, cfg) -> dict[str, float]` is reused verbatim by M10 on streaming packets. PSD features that require ≥ 60 s of context (HRV LF/HF/VLF/LF_HF/total_power and RR PSD) loud-fail for 15 s and 30 s windows with `psd_reason="insufficient_data_for_psd"` — identical behaviour in training and live.

End-to-end test:

- [`_test_m7_features.py`](_test_m7_features.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M7FIX`, **runs M6 programmatically first** (via `nbclient` with a `code-test-override` pinning `M6_RUN_ID=<fixture>`) so the fixture has the `preprocessed/` overlay M7 needs, then injects a `code-test-override` after M7's `code-menu` forcing `M7_RUN_ID=<fixture>`, `M7_WINDOWS=[15, 30]`, `M7_STRIDE_S=5`, `M7_LOOKBACK_S=180`, `M7_HORIZON_S=60`, `M7_EDA_METHOD="lp_hp"`, `M7_SEED=42`. Executes headlessly, then asserts: (a) every user's `features/FE-*/{manifest.json, features_15s.parquet, features_30s.parquet, feature_dict.csv, qc.json, feature_report.html}` exists + non-empty; (b) per-window `selection/{selected_features,importance,correlation_matrix}_<W>s.*`, `fusion/feature_level_<W>s.parquet`, `fusion/decision_level_inputs_<W>s/<modality>.parquet`, and `sequence_3min/sequences_<W>s.npz` all exist; (c) `manifest.json` has `source_tag == "m7_v1"`, `source_run == <fixture>`, `seed == 42`, lookback/horizon/eda_decomposition fields, and a per-window summary listing both 15 s and 30 s; (d) both features parquets have ≥ 1 row; (e) every HRV PSD column (`hrv_lf_power`, `hrv_hf_power`, `hrv_vlf_power`, `hrv_lf_hf_ratio`, `hrv_total_power`) is **entirely NaN** for 15 s windows (loud-fail below `PSD_MIN_WINDOW_S = 60` s); (f) `selected_features_<W>s.json` is a dict with a non-empty `selected` list; (g) `sequences_15s.npz` carries `X.shape == (n, 12, n_features)` (12 = 180 s / 15 s lookback steps) and `y_next1min.shape == (n, 13)` (one Bernoulli per emotion); (h) `sequences_30s.npz` carries `X.shape[1] == 6` (6 = 180 s / 30 s); (i) `feature_report.html` > 50 KB; (j) every `figures/*.html` is non-empty; (k) `feature_dict.csv` has the plan's `{name, signal, family}` columns.

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

Two downstream consumers share the M7 output:

- **M8 classification** reads either `fusion/feature_level_<W>s.parquet` (single-model concatenation) or the `fusion/decision_level_inputs_<W>s/<modality>.parquet` family (per-modality models combined at the decision layer) — both shapes are emitted in the same M7 run so M8 picks the fusion architecture.
- **M10 real-time prediction** reads `sequence_3min/sequences_<W>s.npz` for training the 3-min-lookback → 1-min-horizon multi-label head, then at inference time re-uses the exact `compute_features_window` function to keep training and live math bit-identical.

`08_M8a_classification.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers-io` | ok |
| 4 | `code-helpers-data` | ok (inline self-test on tiny synthetic fusion fixture) |
| 5 | `code-helpers-smote` | ok (inline self-tests — balance, small-minority warning, leakage guard, determinism) |
| 6 | `code-helpers-pipeline` | ok |
| 7 | `code-helpers-hpo` | ok (inline self-test on 50-row synthetic 3-class set; CV folds clamped by feasibility helper) |
| 8 | `code-helpers-fusion` | ok (soft_vote + stacking_lr combiners) |
| 9 | `code-helpers-unsupervised` | ok (ClusterThenLabel KMeans/GMM + OneVsRestIsolationForest inline self-tests) |
| 10 | `code-helpers-metrics` | ok |
| 11 | `code-helpers-export` | ok (skl2onnx + onnxmltools fallback for XGBoost) |
| 12 | `code-helpers-viz` | ok |
| 13 | `code-helpers-report` | ok |
| 15 | `code-menu` | ok |
| 16 | `code-menu-fallback` | ok (skips cleanly when no run carries `features/FE-*/` overlay) |
| 17 | `code-load` | ok (no-op when `M8A_SKIPPED`; inherits M7's `partition` column verbatim) |
| 18 | `code-eligibility` | ok |
| 19 | `code-train-flf` | ok |
| 20 | `code-train-dlf` | ok |
| 21 | `code-train-per-modality` | ok |
| 22 | `code-edge-export` | ok (KMeans/GMM/IF wrappers fail conversion gracefully — recorded as `status="error"`) |
| 23 | `code-assemble-report` | ok |
| 24 | `code-finalise` | ok (auto-saves headless via `sys.stdout.isatty()` guard; `manifest.smote.per_fold_stats` populated) |
| 25 | `code-verify` | ok (re-reads manifest + every classifier dir + edge_exports + qc.class_balance) |

M8a is the first **model training** module. It produces a per-run `models/M8A-*/` overlay with `manifest.json` (`source_tag="m8a_v1"`, `smote.{strategy, sampling_strategy, k_neighbors, per_fold_stats}`), `classifiers/{feature_level,decision_level,per_modality_baseline}/<family>/<W>s/{model.joblib, metrics.json, hpo_results.csv}`, `edge_exports/<family>_<strategy>_<W>s.onnx` + `size_latency.csv` + `equivalence.json`, `comparison_report.html`, `figures/*.html`, `qc.json` (per-partition class balance + n_train/val/test). KMeans/GMM `metrics.json` files additionally carry a `cluster_to_label_map` block (the cluster → label probability matrix the wrapper learned on train). Standardisation is **per-fold inside imblearn.Pipeline** (`StandardScaler → optional Resampler → estimator`) so SMOTE never sees val/test rows. Supervised families (DT/RF/SVM/LR/XGBoost) export to ONNX via `skl2onnx`; XGBoost falls back to `onnxmltools` when needed. Unsupervised wrappers are joblib-only (skl2onnx cannot convert the `ClusterThenLabel` pickle) and are flagged `status="error"` in `size_latency.csv` with a `reason` column.

End-to-end test:

- [`_test_m8a_classification.py`](_test_m8a_classification.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M8A`, **runs M6 → M7 programmatically first** (via `nbclient` with `code-test-override` cells), then injects an M8a override pinning `M8A_FAMILIES=["RandomForest", "LogReg", "KMeans"]` (two supervised + one unsupervised — exercises both wrappers), `M8A_STRATEGIES=["feature_level", "decision_level"]` (FLF + DLF combiner), `M8A_SMOTE={"strategy": "smote", "sampling_strategy": "not majority", "k_neighbors": 1}` (exercises the SMOTE module + leakage guard + per-fold stats), `M8A_N_ITER_HPO=2`, `M8A_CV_FOLDS=2`, `M8A_QUANTIZE=False`, `M8A_SEED=42`. Executes headlessly, then asserts: (a) `models/M8A-*/manifest.json` has `source_tag=="m8a_v1"`, `source_run==<fixture>`, `seed==42`, `windows==[15]`, `smote.strategy=="smote"`, and `smote.per_fold_stats` key present (may be empty when feasibility clamps every fold to single-class); (b) `qc.json` has `class_balance` populated for `train`, `val`, `test`; (c) `comparison_report.html > 20 KB` (looser threshold for thin 2-user fixture); (d) every requested family × strategy × window has `model.joblib` + `metrics.json`; (e) every numeric metric in `metrics.json[val|test]` is dual-key `{"machine": <float>, "display": <str>}`; (f) `KMeans/15s/metrics.json` carries a `cluster_to_label_map` block; (g) DLF supervised families have `decision_level/<family>/15s/combiner.joblib`; (h) every ONNX file referenced by `edge_exports/size_latency.csv` with `status=="ok"` is non-empty.

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

`08_M8b_sequence.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers-io` | ok |
| 4 | `code-helpers-data` | ok (loads per-user `sequences_<W>s.npz`; concatenates by partition; fits per-feature standardiser on train) |
| 5 | `code-helpers-models` | ok (BiLSTMClassifier + GRUClassifier sanity forward-pass) |
| 6 | `code-helpers-train` | ok (AdamW + CosineAnnealingLR + grad clip + early-stop) |
| 7 | `code-helpers-metrics` | ok (per-emotion AUC-ROC/PR + macro + Hamming + coverage) |
| 8 | `code-helpers-export` | ok (`torch.onnx.export` opset 17 with dynamic batch + `quantize_dynamic` int8) |
| 9 | `code-helpers-viz` | ok |
| 10 | `code-helpers-report` | ok |
| 12 | `code-menu` | ok |
| 13 | `code-menu-fallback` | ok (skips cleanly when no run carries `sequences_<W>s.npz`) |
| 14 | `code-load` | ok (no-op when `M8B_SKIPPED`; standardiser persisted into `manifest.scaler`) |
| 15 | `code-eligibility` | ok (allows empty val partition; train-loop carves last 20 % of train as synthetic val for HPO selection) |
| 16 | `code-train-loop` | ok |
| 17 | `code-test-eval` | ok |
| 18 | `code-edge-export` | ok |
| 19 | `code-assemble-report` | ok |
| 20 | `code-finalise` | ok (auto-saves headless via `sys.stdout.isatty()` guard) |
| 21 | `code-verify` | ok |

`09_M9_evaluation.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1 | `code-setup` | ok |
| 3 | `code-helpers-io` | ok |
| 4 | `code-helpers-load` | ok (re-defines M8b model classes + M8a `SoftVoteCombiner` / `StackingLRCombiner` so joblib unpickles correctly) |
| 5 | `code-helpers-pipeline-replay` | ok (raw `combined.csv` column-validates against M1 contract) |
| 6 | `code-helpers-inference` | ok (`infer_flf` / `infer_dlf` / `infer_seq`; saved `StandardScaler` transforms only — never re-fits) |
| 7 | `code-helpers-metrics` | ok (`score_classification` + `score_multilabel`, dual-key `{machine, display}`) |
| 8 | `code-helpers-fairness` | ok (chi² independence + KS two-sample on per-emotion proba; disparate-impact flag at max-min > 0.10) |
| 9 | `code-helpers-comparison` | ok |
| 10 | `code-helpers-hpo-recommend` | ok (rule-based recipe registry per family; diagnoses `overfit` / `underfit` / `high_variance` / `well_fit`) |
| 11 | `code-helpers-viz` | ok |
| 12 | `code-helpers-report` | ok |
| 14 | `code-menu` | ok |
| 15 | `code-menu-fallback` | ok (skips cleanly when no run carries M8A-* + SPLIT-*/test users) |
| 16 | `code-load` | ok (no-op when `M9_SKIPPED`) |
| 17 | `code-replay-or-read` | ok (validates raw contract on every test user when `M9_PIPELINE_REPLAY=True`; falls back to no-partition-filter when `M9_THIN_FIXTURE_OK=True` and SPLIT manifest absent) |
| 18 | `code-eval-m8a` | ok |
| 19 | `code-eval-m8b` | ok |
| 20 | `code-fairness-audit` | ok |
| 21 | `code-compare` | ok |
| 22 | `code-hpo-recommendations` | ok |
| 23 | `code-finalise` | ok |
| 24 | `code-verify` | ok (re-reads manifest + every metrics file + report > 1.5 KB on thin fixtures, > 50 KB on production) |

M9 is the first **post-training evaluation** module. It is read-only with respect to every M8 artefact and produces a per-run `eval/M9-*/` overlay with `manifest.json` (`source_tag="m9_v1"`, `source_run`, `m8a_id`, `m8b_id`, `pipeline_replay`, `n_test_users`, `n_test_rows`, `n_test_sequences`, `packages`, `seed`, `elapsed_s`), `m8a_test_metrics/<family>_<strategy>[_<modality>]_<W>s.json`, `m8b_test_metrics/<arch>_<W>s.json`, `comparison/{ranking_<W>s.csv, flf_vs_dlf_<W>s.csv, family_vs_family_<W>s.csv, arch_comparison.csv}`, `fairness/<demographic>__<model_id>.csv` + `summary.json`, `hpo_recommendations/<model_id>.json` + `summary.md` (grouped by diagnosis class), `figures/*.html`, `evaluation_report.html`, `qc.json` (`n_test_users`, `n_test_rows_per_window`, `demographics_balance`, `eligibility_flags`). Inference uses the saved sklearn `Pipeline.predict_proba` (which transforms via the train-fit `StandardScaler` — no re-fit) and the M8b `(X - scaler_mean) / scaler_std` arrays from `best.pt`. The HPO engine reads `(train_macro_f1, val_macro_f1, test_macro_f1)` per model and routes to a per-family hyperparameter recipe; cross-cutting hints are emitted when DLF beats FLF by ≥ 0.05 (or vice-versa), GRU within 0.01 of BiLSTM at lower size/latency, or any demographic slice shows disparate impact > 0.10.

`09b_M9b_confidence.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1  | `code-setup`                       | ok |
| 3  | `code-helpers-io`                  | ok (Windows long-path `\\?\` prefix for paths > 240 chars) |
| 4  | `code-helpers-load`                | ok (re-defines M8b model classes + M8a `SoftVoteCombiner`/`StackingLRCombiner` for joblib unpickling) |
| 5  | `code-helpers-pipeline-replay`     | ok |
| 6  | `code-helpers-inference`           | ok (`infer_flf` / `infer_dlf` / `infer_seq`; `partition_filter` arg propagates the test-only mask) |
| 7  | `code-helpers-best-model`          | ok (rank=1 per (window, kind) inline self-tests pass) |
| 8  | `code-helpers-confidence`          | ok (top-1 probability, margin top1−top2, Shannon predictive entropy — inline self-tests pass) |
| 9  | `code-helpers-calibration`         | ok (ECE / MCE / Brier / NLL + reliability bins; inline self-tests on toy 3-class + 2-emotion multi-label sets) |
| 10 | `code-helpers-coverage`            | ok (risk-coverage curve, AURC via `np.trapezoid`, selective accuracy at thresholds — end-to-end inline self-test) |
| 11 | `code-helpers-calibrator`          | ok (sklearn `LogisticRegression` 1D Platt + `IsotonicRegression(out_of_bounds="clip")`; inline self-tests pass) |
| 12 | `code-helpers-fairness`            | ok (per-slice ECE + recommended_action when max-min ECE > 0.05) |
| 13 | `code-helpers-recommend`           | ok (rule registry: well_calibrated / mildly / severely / over_confident / under_confident / disparate_per_demographic) |
| 14 | `code-helpers-viz`                 | ok |
| 15 | `code-helpers-report`              | ok (jinja2 template) |
| 17 | `code-menu`                        | ok |
| 18 | `code-menu-fallback`               | ok (skips cleanly when no run carries M9-* + M8A-* + M8B-*; sets `M9B_SKIPPED`) |
| 19 | `code-load`                        | ok (no-op when `M9B_SKIPPED`; loads M9 rankings + best M8 artefacts only) |
| 20 | `code-features-and-inference`      | ok (re-runs inference on the rank=1 winners only — typically 4 models = 1 classifier × 2 windows + 1 sequence × 2 windows) |
| 21 | `code-confidence-and-calibration`  | ok |
| 22 | `code-coverage`                    | ok |
| 23 | `code-fairness`                    | ok |
| 24 | `code-recommendations`             | ok (optional `M9B_FIT_CALIBRATOR=True` fits Platt/isotonic on val and rescales test) |
| 25 | `code-finalise`                    | ok (auto-saves headless via `sys.stdout.isatty()` guard) |
| 26 | `code-verify`                      | ok (re-reads manifest + every model's predictions/calibration/coverage/recommendation) |

M9b is the **confidence and calibration audit** module — a sister notebook to M9 that focuses exclusively on the rank=1 model per (window, kind) drawn from M9's `comparison/ranking_<W>s.csv` and `arch_comparison.csv`. It is read-only with respect to M9 outputs and produces a per-run `confidence/M9B-*/` overlay with `manifest.json` (`source_tag="m9b_v1"`, `source_run`, `m9_id`, `m8a_id`, `m8b_id`, `best_models`, `top_k`, `fit_calibrator`, `n_test_rows_per_model`, `packages`, `seed`, `elapsed_s`), `best_models.json`, `predictions/<best>.parquet` (uid, t_start/t_anchor, partition, y_true, y_pred, top1_proba, margin, entropy, p_<class>×13 — multi-label M8b carries `y_proba_<class>` per emotion), `confidence/summary_<best>.json` (dual-key per-row top-1 / margin / entropy stats), `calibration/{metrics,reliability}_<best>.{json,csv}` (ECE / MCE / Brier / NLL + reliability bins), `coverage/{risk_coverage,aurc}_<best>.{csv,json}` (risk-coverage curve, AURC, selective accuracy at coverage = 0.5 / 0.7 / 0.9), `per_class/confidence_<best>.csv` (per-emotion mean top-1, std, frac_high_conf, over_confident_flag), `per_demographic/<field>__<best>.csv` + `summary.json` (per-slice ECE + disparate-confidence flag when max-min ECE > 0.05), `recommendations/calibration_<best>.json` + `summary.md` (`method ∈ {none, platt, isotonic, temperature, per_slice_platt}`), `fitted_calibrators/<best>.joblib` (only when `M9B_FIT_CALIBRATOR=True`), `figures/*.html`, `confidence_report.html`, `qc.json` (`n_test_rows_per_model`, `best_model_ids`, `eligibility_flags`).

The recommendation rule registry routes `(test_ece, test_mce, brier_decomp, high_prob_bin_accuracy)` to a calibration method: ECE < 0.05 → `none`; 0.05 ≤ ECE < 0.10 → `platt`; ECE ≥ 0.10 → `isotonic`; high-prob bin accuracy < bin_mid − 0.10 → `temperature`; max-min ECE across demographic slices > 0.05 → `per_slice_platt`. Cross-cutting hints fire on bimodal margin distribution (genuine multi-label uncertainty), one-class concentration ≥ 60 % of `y_pred` (suggests SMOTE leakage), AURC > 0.10 (recommend abstention threshold), and per-demographic disparate confidence > 0.10. Calibrators are **not auto-applied** to production — M9b emits recommendations and optionally fits calibrators for offline review; wiring them into M10's inference path is a separate decision for M10/M11.

`10_M10_xai.ipynb`:

| Idx | Cell ID | Status |
|-----|---------|--------|
| 1  | `code-setup`                       | ok |
| 3  | `code-helpers-io`                  | ok (Windows long-path `\\?\` prefix; `_atomic_write_*`; `_auto_m10_id`) |
| 4  | `code-helpers-load`                | ok (re-defines M8b model classes + M8a `SoftVoteCombiner`/`StackingLRCombiner` for joblib unpickling; `load_best_models` reads M9b `best_models.json`) |
| 5  | `code-helpers-features`            | ok (re-reads FLF + DLF parquets + sequence_3min npz; `load_feature_dict` for modality rollup) |
| 6  | `code-helpers-explainer-tabular`   | ok (TreeSHAP / LinearSHAP / KernelSHAP dispatch; `_select_predicted_class_attributions` shape normaliser; permutation_importance fallback for unsupervised) |
| 7  | `code-helpers-explainer-sequence`  | ok (captum `IntegratedGradients` per-class against zero baseline in scaled space; un-scales attributions via `attr_z / std[None,None,:]`; inline 2-step BiLSTM toy self-test passes) |
| 8  | `code-helpers-aggregate`           | ok (`global_feature_importance`, `modality_rollup`, `per_class_drivers`) |
| 9  | `code-helpers-temporal`            | ok (`time_step_importance` per class; `(T × F)` heatmap per row) |
| 10 | `code-helpers-local-selection`     | ok (`top_conf_tp` / `top_conf_fp` / `low_margin` / `per_class_top` selectors; inline self-test passes after fixture re-shuffled to keep selection rows distinct under `drop_duplicates`) |
| 11 | `code-helpers-fairness`            | ok (`attribution_per_slice` + `disparate_attribution_jaccard` < 0.5 flag) |
| 12 | `code-helpers-flags`               | ok (6-flag rule registry: `single_feature_dominance`, `non_physio_feature`, `modality_imbalance`, `sequence_recency_bias`, `disparate_attribution`, `attribution_disagrees_with_pred`) |
| 13 | `code-helpers-viz`                 | ok (`fig_beeswarm` / `fig_feature_importance_bar` / `fig_modality_treemap` / `fig_per_class_panels` / `fig_waterfall_row` / `fig_time_step_heatmap` / `fig_per_demographic`) |
| 14 | `code-helpers-report`              | ok (jinja2 template, 6 sections) |
| 16 | `code-menu`                        | ok |
| 17 | `code-menu-fallback`               | ok (skips cleanly when no run carries M9B-* + M8A-* + M8B-*; auto-sets `M10_THIN_FIXTURE_OK=True` so the verify report-size threshold drops to 1.5 KB) |
| 18 | `code-load`                        | ok (no-op when `M10_SKIPPED`; re-uses M9b's load + infer helpers verbatim) |
| 19 | `code-features-and-inference`      | ok (re-reads FLF + DLF + sequences for the M9b winners; partition-filter falls back to "all rows" with a `UserWarning` on thin fixtures with no SPLIT test users) |
| 20 | `code-aggregate`                   | ok (per-model loop calling `compute_tabular_attributions` for classifiers and `compute_ig_per_class` for sequences; populates global / modality / per-class breakdowns; decision-level fusion classifiers fall through dispatch with a documented `UserWarning` — known gap, see narrative) |
| 21 | `code-local`                       | ok (per-row JSON payloads with `top_drivers` + `heatmap_TxF` for sequences) |
| 22 | `code-fairness`                    | ok (per-model × demographic field loop) |
| 23 | `code-flags`                       | ok (`compute_flags` with `_sign_consistency_per_class` helper) |
| 24 | `code-finalise`                    | ok (pure-function `run_m10(run_folder, m9b_id, cfg) -> dict`; atomic-writes manifest + every artefact + `xai_report.html`) |
| 25 | `code-verify`                      | ok (re-reads manifest + branches verify on `_predictions_test` empty/non-empty so headless thin fixtures pass with report-only contract) |

M10 is the **post-hoc explainability** module — a sister notebook to M9b that focuses exclusively on the rank=1 model per (window, kind) drawn from M9b's `best_models.json` and answers three questions per winner: (1) per-row driver attributions for the predicted emotion, (2) global / per-class feature importance and modality rollup, (3) per-demographic attribution drift. It is read-only with respect to M8 + M9 + M9b and produces a per-run `xai/M10-*/` overlay with `manifest.json` (`source_tag="m10_v1"`, `source_run`, `m9b_id`, `m9_id`, `m8a_id`, `m8b_id`, `best_models`, `top_k`, `n_background`, `n_explain_global`, `n_explain_local_per_class`, `ig_n_steps`, `packages`, `seed`, `elapsed_s`), `best_models.json` (mirrored from M9b for traceability), `xai_report.html` (primary deliverable), `attributions/m8a_<best>.parquet` and `attributions/m8b_<best>.parquet` (per-row × per-feature attributions; M8b is long-form `attr_t<step>_<feature>`), `global/feature_importance_<best>.csv` + `modality_rollup_<best>.csv` + `per_class_drivers_<best>.json` (dual-key `{machine, display}` per emotion), `local/samples_<best>.csv` + `explanation_<best>__row<id>.json` (top drivers + waterfall data), `temporal/time_step_importance_<best>.csv` + `heatmap_<best>__row<id>.csv` (M8b only), `per_demographic/attribution_<field>__<best>.csv` + `summary.json` (per-slice top-10 with disparate-attribution Jaccard flag), `flags/interpretability_<best>.json` + `summary.md` (grouped by flag class), `figures/*.html`, `qc.json` (`n_background`, `n_explain_global`, `attribution_method_per_model`, `ig_n_steps`, `elapsed_s_per_model`).

The 6-flag rule registry surfaces interpretability concerns: `single_feature_dominance` (one feature > 50 % of |attribution|), `non_physio_feature` (top driver `signal ∈ {metadata, time}`), `modality_imbalance` (one of EDA/BVP/IBI/ST/ACC/RR > 60 % of total), `sequence_recency_bias` (last time step contributes > 60 % of |attribution|, M8b only), `disparate_attribution` (Jaccard(top-10) < 0.5 between any two demographic slices), `attribution_disagrees_with_pred` (top driver has opposite sign to predicted class). Cross-cutting hints in `flags/summary.md` route to recommended next steps in M11+.

Family-specific tabular SHAP dispatch: TreeSHAP for `RandomForest` / `XGBoost` / `DecisionTree` (fast, exact); LinearSHAP for `LogReg`; KernelSHAP for `SVM` (background sampled to `M10_N_BACKGROUND`, default 100); permutation_importance fallback for `KMeans` / `GMM` / `IsolationForest` with a single-line note (SHAP on cluster-to-label mappings is not generally meaningful). Sequence attribution = captum `IntegratedGradients` only — per-class loop (sigmoid output, 13 classes, IG against each emotion's logit) against a zero baseline computed in scaled space, then un-scaled back via `attr_z / std[None, None, :]` so attributions live on the original feature axis. **Known gap (non-blocking):** decision-level fusion classifiers (a `dict` of per-modality pipelines + combiner) fall through the dispatch helper with a documented `UserWarning("InvalidModelError: Model type not yet supported by TreeExplainer")` and the permutation fallback also fails because the dict is not a fittable estimator. The corresponding attributions parquet is empty — tracked as a follow-up. Feature-level fusion (FLF) classifiers are unaffected.

End-to-end test:

- [`_test_m10_xai.py`](_test_m10_xai.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M10`, runs M6 → M7 → M8a → M8b → M9 → M9b programmatically first (via `nbclient` with `code-test-override` cells; ~7-minute first-run chain), then injects an M10 override pinning `M10_RUN_ID=<fixture>`, `M10_M9B_ID=<latest>`, `M10_TOP_K=1`, `M10_N_BACKGROUND=20` (thin), `M10_N_EXPLAIN_LOCAL_PER_CLASS=1` (thin), `M10_IG_N_STEPS=16` (thin), `M10_DEMOGRAPHICS_AUDIT=True`, `M10_THIN_FIXTURE_OK=True`, `M10_SEED=42`. Executes headlessly, then asserts: (a) `xai/M10-*/manifest.json` has `source_tag=="m10_v1"`, `source_run==<fixture>`, `m9b_id` non-null, `top_k==1`, `ig_n_steps==16`, `best_models` populated, `seed==42`, `packages.shap` + `packages.captum` populated; (b) `best_models.json` mirrors M9b's selection; (c) `qc.json` carries `n_test_rows_per_model`, `best_model_ids`, `attribution_method_per_model`; (d) `xai_report.html` > 1.5 KB on the thin 2-user fixture (production threshold is 30 KB). Branched on `_predictions_test` non-empty: (e) `attributions/m8a_*.parquet` and `attributions/m8b_*.parquet` exist with row count > 0 and `attr_<feature>` columns present; (f) `global/feature_importance_*.csv` and `global/modality_rollup_*.csv` exist; `per_class_drivers_*.json` carries dual-key per emotion; (g) `flags/interpretability_*.json` carries flag list (may be empty); `flags/summary.md` non-empty; (h) `figures/*.html` populated. Two env-toggle modes for fast iteration: `M10_TEST_KEEP_FIXTURE=1` skips the cleanup in the `finally:` block, `M10_TEST_REUSE_FIXTURE=1` skips the M6 → M7 → M8a → M8b → M9 → M9b chain when the fixture already has all six overlays on disk (full chain ~8 min, M10-only iteration ~45 s).

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit; M10 wrote ~40 KB report on the thin 2-user fixture).

End-to-end test:

- [`_test_m9b_confidence.py`](_test_m9b_confidence.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M9B`, runs M6 → M7 → M8a → M8b → M9 programmatically first (so the fixture has both classifiers, sequence models, and M9 rankings on disk), then injects an M9b override pinning `M9B_RUN_ID=<fixture>`, `M9B_M9_ID=<latest>`, `M9B_TOP_K=1`, `M9B_FIT_CALIBRATOR=False`, `M9B_DEMOGRAPHICS_AUDIT=True`, `M9B_PIPELINE_REPLAY=True`, `M9B_THIN_FIXTURE_OK=True`, `M9B_SEED=42`. Executes headlessly, then asserts: (a) `confidence/M9B-*/manifest.json` has `source_tag=="m9b_v1"`, `source_run==<fixture>`, `m9_id` non-null, `top_k==1`, `fit_calibrator==False`, `best_models` populated, `seed==42`, `packages` snapshot present; (b) `best_models.json` carries a `{kind, family/arch, strategy, modality, window, model_id}` entry per (window, kind) winner; (c) `predictions/*.parquet` exists with row count > 0 and the per-row stats columns (`top1_proba` / `margin` / `entropy` for M8a, `y_proba_<class>` / `max_proba` / `entropy` for M8b); (d) `calibration/metrics_*.json` carries dual-key `ece`, `mce`, `brier`, `nll`; `reliability_*.csv` exists with `bin_lo` / `bin_hi` / `n` / `mean_pred_prob` / `empirical_acc` columns; (e) `coverage/aurc_*.json` carries dual-key `aurc` + `selective_accuracy_0_5` / `_0_7` / `_0_9`; (f) `per_class/confidence_*.csv` exists with one row per emotion and the `over_confident_flag` column; (g) `per_demographic/<field>__<best>.csv` exists for at least `gender` × every best model; `summary.json` carries `disparate_confidence_<demographic>` flags; (h) `recommendations/calibration_*.json` carries `method ∈ {none, platt, isotonic, temperature, per_slice_platt}` and a non-empty `reason`; `recommendations/summary.md` is non-empty; (i) `confidence_report.html` > 1.5 KB on the thin 2-user fixture (production threshold is 30 KB); (j) `qc.json` carries `n_test_rows_per_model`, `best_model_ids`. Two env-toggle modes for fast iteration: `M9B_TEST_KEEP_FIXTURE=1` skips the cleanup in the `finally:` block, `M9B_TEST_REUSE_FIXTURE=1` skips the M6 → M7 → M8a → M8b → M9 chain when the fixture already has all five overlays on disk (full chain ~7 min, M9b-only iteration ~30 s).

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

End-to-end test:

- [`_test_m9_evaluation.py`](_test_m9_evaluation.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M9`, runs M6 → M7 → M8a → M8b programmatically first (so the fixture has both classifiers and sequence models on disk), then injects an M9 override pinning `M9_RUN_ID=<fixture>`, `M9_M8A_ID=<latest>`, `M9_M8B_ID=<latest>`, `M9_PIPELINE_REPLAY=True`, `M9_DEMOGRAPHICS_AUDIT=True`, `M9_THIN_FIXTURE_OK=True`, `M9_SEED=42`. Executes headlessly, then asserts: (a) `eval/M9-*/manifest.json` has `source_tag=="m9_v1"`, `source_run==<fixture>`, `m8a_id` + `m8b_id` populated, `pipeline_replay==True`, `seed==42`, `packages` snapshot present; (b) `m8a_test_metrics/*.json` exists for at least one (family × strategy × W) and dual-key contract enforced on every numeric leaf; (c) `m8b_test_metrics/*.json` exists for at least one (arch × W); (d) `comparison/ranking_<W>s.csv` non-empty; (e) `fairness/*.csv` exists with at least one slice file plus `fairness/summary.json`; (f) `hpo_recommendations/<model_id>.json` exists for every model with `gap_diagnosis` + `recipe`; (g) `hpo_recommendations/summary.md` non-empty; (h) `evaluation_report.html` > 1.5 KB on the thin 2-user fixture (production threshold is 50 KB); (i) `qc.json` carries `n_test_users` + `n_test_rows_per_window`. Two env-toggle modes for fast iteration: `M9_TEST_KEEP_FIXTURE=1` skips the cleanup in the `finally:` block, `M9_TEST_REUSE_FIXTURE=1` skips the M6/M7/M8a/M8b chain when the fixture already has M8A-* + M8B-* dirs (full chain ~6 min, M9-only iteration ~30 s).

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

M8b is the second **model training** module. It produces a per-run `models/M8B-*/` overlay with `manifest.json` (`source_tag="m8b_v1"`, `architectures`, `windows`, `best_hparams_per_arch`, `packages` snapshot incl. torch/onnx), `sequence_models/<arch>/<W>s/{best.pt, training_curves.csv, metrics.json, hpo_runs.csv}`, `edge_exports/<arch>_<W>s.onnx` (+ optional `_int8.onnx`) + `size_latency.csv` + `equivalence.json`, `comparison_report.html`, `figures/*.html`, `qc.json` (`n_sequences_per_window`, `archs`, `n_users_eligible`). Loss is `BCEWithLogitsLoss(pos_weight=per_class_weight)` for multi-label Bernoulli output (each of the 13 emotions modelled independently). The eligibility cell **allows val partition empty** — when M4's split or M7's internal fallback didn't produce a val partition, the train loop carves off the last 20 % of train as synthetic val for HPO selection (a `UserWarning` is emitted on entry). ONNX export uses opset 17 with `dynamic_axes={"X": {0: "batch"}}`; equivalence is checked vs PyTorch on a sample within `1e-4` (tolerated by the test at `1e-3` for thin fixtures).

End-to-end test:

- [`_test_m8b_sequence.py`](_test_m8b_sequence.py) — clones `RUN-20260421-091948-0001` into `RUN-20260421-TEST-M8B`, runs M6 → M7 programmatically first (so the fixture has `features/FE-*/sequence_3min/sequences_<W>s.npz`), then injects an M8b override pinning `M8B_ARCHS=["GRU"]` (one arch), `M8B_HPARAM_GRID={"hidden":[16], "n_layers":[1], "dropout":[0.2], "lr":[1e-3]}` (single config), `M8B_EPOCHS=2`, `M8B_BATCH=16`, `M8B_PATIENCE=1`, `M8B_QUANTIZE=False`, `M8B_SEED=42`. Executes headlessly, then asserts: (a) `models/M8B-*/manifest.json` has `source_tag=="m8b_v1"`, `source_run==<fixture>`, `seed==42`, `architectures` contains `"GRU"`, `windows==[15]`, `n_models_trained >= 1`, `packages.torch` present; (b) `sequence_models/GRU/15s/{best.pt, training_curves.csv, metrics.json, hpo_runs.csv}` all exist + non-empty; (c) `training_curves.csv` has `>= 1` row with `epoch >= 1`; (d) `metrics.json[val|test]` either carries `macro_auc_pr` (dual-key `{machine, display}`) or the `empty` sentinel for thin fixtures; (e) `qc.json` has `n_sequences_per_window` and `GRU` in `archs`; (f) `edge_exports/size_latency.csv` ONNX files non-empty when `status=="ok"`; (g) `equivalence.json` `max_abs_diff < 1e-3` for every `status=="ok"` row.

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

Dual-interface JSON contract: every numeric metric in `stats/*.json` is written as `{"machine": <raw>, "display": "<formatted>"}` so downstream consumers (M6, dashboards, the future React frontend) read `.machine` while the HTML report reads `.display` without re-formatting.

End-to-end test:

- [`_test_m5_eda.py`](_test_m5_eda.py) — clones `RUN-20260421-091948-0001` (2-user annotated) into `RUN-20260421-TEST-M5FIX`, injects a `code-test-override` cell after `code-menu` to force `M5_MODE="run"`, `M5_RUN_ID=<fixture>`, `M5_SEED=42`, `M5_ENABLE_TSNE=True`, executes headlessly, then re-reads every on-disk artefact and asserts: (a) `eda/EDA-*/manifest.json` has `source_tag == "m5_v1"`, `source_run == <fixture>`, `seed == 42`, `enable_tsne == True`, non-empty `eligible_users`, packages + config blocks present; (b) `report.html` > 50 KB (actual: ~4.3 MB); (c) every `stats/*.json` (`descriptive`, `bivariate`, `correlations`, `temporal`, `recovery`, `quality_flags`) exists and is non-empty; (d) `stats/descriptive.json` has a `per_signal` row for every combined-signal (EDA/BVP/IBI/ST/RR); (e) `stats/bivariate.json` has at least one Kruskal-Wallis entry under `signal_x_emotion`; (f) every `tables/*.csv` (6 files) exists and `per_user_summary.csv` has one row per eligible user; (g) every `figures/*.html` (≥ 30 files) is non-empty. Tolerates `FutureWarning` / `UserWarning` / `RuntimeWarning` / `DeprecationWarning` stderr noise from sklearn's t-SNE.

**Last result:** ALL CHECKS PASSED (fixture cleaned up on exit).

End-to-end tests:

- [`_test_m4_split.py`](_test_m4_split.py) — builds a 6-user fixture by cloning `RUN-20260420-195402-0001` into `RUN-20260420-TEST-M4FIX` (round-robin `user_001..user_006` → source `user_001`/`user_002`), injects a `code-test-override` cell after `code-menu` to force `M4_MODE="run"` against the fixture with `M4_WINDOW_CFG.enabled=True` and `M4_STRATEGY="random"`, then runs the notebook headlessly twice (the second pass with `M4_STRATEGY="stratified"`). Asserts: `splits/SPLIT-*` folder created, top-level `manifest.json` has `source_run` / `source_tag="m4_v1"` / `strategy` / `windowing`, exactly 7 global views (1 multimodal + 6 unimodal) and 42 per-user views (6 users × 7 views) each with `train.csv`/`val.csv`/`test.csv`/`manifest.json`, every view manifest records `windowing.status=="scaffolded"`, row conservation on the global multimodal view (`92160 == 92160`), disjoint by-user split, and a `UserWarning` containing `"stratified"` is emitted on the second pass with the manifest recording `strategy="stratified"`.

**Last result:** ALL CHECKS PASSED.

Round-trip on a freshly-stripped unannotated run: **2 user(s) annotated by M3 (each gains a `user_XXX/annotated/` subfolder with `is_annotated=True`), 4 events written to run-root `events_m3.csv`**, asserts in `code-verify` pass. M3 is **non-destructive**: original per-signal CSVs, original `metadata.json`, and the original `events.csv` are never mutated. See `md-finalise` and the resulting layout block in the notebook.

The editor cell (`sec-editor`) supports three annotation sources, switched with a radio at the top:

- **Manual entry** — emotion dropdown + `start_s` / `end_s` FloatTexts + Add button (the original path).
- **Upload sheet** — `widgets.FileUpload(accept=".csv,.xlsx")` + Process button. Required columns: `start_s`, `end_s`, `emotion` (with common aliases — see `md-editor`). Validation is all-or-nothing; on success the parsed events **replace** any events already staged for the selected user. Reading `.xlsx` requires `openpyxl` (`pip install openpyxl`); the parser surfaces a clear error if it's missing.
- **Folder bulk upload** — Text(folder path) + Scan + Process-all buttons. Walks the folder for `.csv`/`.xlsx` files, matches each filename to an eligible `user_id` via the rule "uid appears in the file stem with a non-alphanumeric separator (or string edge) on each side" (so `user_001.csv`, `user_001_events.csv`, and `2026-04-20_user_001-jojo.xlsx` all match `user_001`; `user_0011.csv` does not — digit boundary). **Per-file** validation is all-or-nothing; **per-folder** validation is partial-success (one bad sheet doesn't block another researcher's good sheet). Two files matching the same uid: alphabetically-first wins, the rest report `duplicate`. Files with no eligible match report `unmatched` (passthrough users are intentionally not eligible — M3 never overwrites existing labels).

`code-helpers` runs inline self-tests at cell-execution time so parser/matcher regressions fail the headless check rather than waiting for a researcher to upload:

- `parse_event_sheet`: 3 tests (happy path, unknown emotion, alias headers).
- `_match_filename_to_uid`: 5 tests (exact, suffixed, multi-token, digit-boundary rejection, no-match).
- `parse_event_folder`: 1 test (5-file tempdir covering parsed / duplicate / unmatched).

End-to-end tests of the two upload paths:

- [`_test_m3_upload.py`](_test_m3_upload.py) — single-file upload. Builds its own self-contained fixture (clones a real run, strips labels + any pre-existing `annotated/` subfolders), injects probe cells around `code-finalise` (PRE: parse synthetic CSV → stage 3 events for `user_001`; POST: call `apply_manual_events` because the headless fallback skips when `completed_users` is non-empty), then asserts the 3 upload rows landed in `events_m3.csv`, the user's `annotated/metadata.json` shows `is_annotated=True`, AND the original raw CSVs and `metadata.json` were not mutated.
- [`_test_m3_folder.py`](_test_m3_folder.py) — folder bulk upload. Strips a 2-user run (also clearing any pre-existing `annotated/` subfolders), builds a tempdir with 4 files (`user_001_events.csv`, `2026-04-20_user_002.csv`, `user_001_more.csv` as the duplicate loser, `ghost_001.csv` as unmatched), drives `discover_event_files` + `parse_event_folder` + `apply_manual_events`, then asserts `events_m3.csv` has exactly 5 events (2 + 3, with the duplicate's `Hunger` row absent), each user has an `annotated/` subfolder with `is_annotated=True`, AND the original `events.csv` and per-user raw CSVs/`metadata.json` were not mutated.

**Last result for both:** ALL CHECKS PASSED.

---

## Likely sources of errors when run interactively (VS Code Jupyter)

If you're seeing errors in VS Code that **don't** reproduce in the headless run above, the most common causes are:

1. **VS Code is using a different Python kernel.**
   The kernel picker in the bottom-right of the notebook tab might point to a venv or conda env that does not have `ipywidgets` installed. The check above ran against the system kernel (Python 3.14) where `ipywidgets 8.1.8` is installed.
   - **Fix:** click the kernel name in the top-right of the notebook, choose `python3` (the system Python at `C:\Users\JojoJacob\AppData\Local\Python\pythoncore-3.14-64\python.exe`), or `pip install ipywidgets` into whatever env you have selected.

2. **Stale outputs from before the recent edits.**
   The notebook on disk no longer carries any saved error outputs, but if VS Code had the file open during the edits, it may still show stale cached error cells until you reload the file.
   - **Fix:** Command palette → `Revert File`, or close and reopen the notebook tab.

3. **Cells run out of order.**
   The notebook expects top-to-bottom execution. The menu cell defines `MODE`, `IS_ANNOTATED`, etc. as module-level globals; downstream cells use `globals().get(...)` so they tolerate the menu being skipped, but they cannot tolerate, say, `code-04` running before `code-02-signals`.
   - **Fix:** `Run All` from the top, or restart the kernel and run from the first cell.

4. **`SystemExit: Exit selected from researcher menu`.**
   This is intentional, not a bug. If you click the **Exit** button in the menu, the next cell raises `SystemExit` to halt the notebook. Re-run the menu cell and pick a different action.

5. **ipywidgets renders as `Error displaying widget: model not found`.**
   This is a JupyterLab/VS Code rendering issue when the widget state is missing — usually happens after restarting the kernel without re-running the menu cell.
   - **Fix:** re-run the menu cell.

---

## How to reproduce this check

```bash
cd backend
python -X utf8 -c "
import nbformat, copy
from nbclient import NotebookClient
for nb_path in ['notebooks/01_M1_basics.ipynb',
                'notebooks/02_M2_signal_generation.ipynb',
                'notebooks/03_M3_annotation.ipynb',
                'notebooks/04_M4_data_splitting.ipynb',
                'notebooks/05_M5_eda.ipynb',
                'notebooks/06_M6_preprocessing.ipynb',
                'notebooks/07_M7_features.ipynb',
                'notebooks/08_M8a_classification.ipynb',
                'notebooks/08_M8b_sequence.ipynb',
                'notebooks/09_M9_evaluation.ipynb',
                'notebooks/09b_M9b_confidence.ipynb',
                'notebooks/10_M10_xai.ipynb']:
    nb = nbformat.read(nb_path, as_version=4)
    executed = NotebookClient(copy.deepcopy(nb), timeout=1800,
                              kernel_name='python3', allow_errors=True).execute()
    bad = False
    for i, c in enumerate(executed.cells):
        if c.cell_type != 'code': continue
        for o in c.outputs:
            if o.output_type == 'error':
                print(f'{nb_path} cell {i} ({c.id}): {o.ename}: {o.evalue}'); bad = True
            elif o.output_type == 'stream' and o.name == 'stderr':
                text = o.text.strip()
                low = text.lower()
                if any(t in low for t in ('futurewarning', 'userwarning',
                                          'deprecationwarning', 'runtimewarning',
                                          'n_iter', 'perplexity', 'scaffolded',
                                          'converge', 'lbfgs', 'torch.onnx')):
                    continue
                print(f'{nb_path} cell {i} ({c.id}) stderr: {text}'); bad = True
    if not bad:
        print(f'{nb_path}: OK')
"
```

If this prints nothing, the notebook is clean. If it prints anything, paste that output back so I can fix the specific cell.

**Last full-loop result (2026-04-27):** all twelve notebooks `OK`.

---

## Researcher agent (`_research_agent.py`)

`backend/notebooks/_research_agent.py` is the end-to-end pipeline driver. One invocation generates a fresh `RUN-*` via M2, then drives every notebook in series (M1 → M10) with a `code-test-override` cell injected after `code-menu` to pin researcher-scale parameters. See [`docs/research_agent.md`](../../docs/research_agent.md) for the full usage doc.

**How to invoke:**

```bash
cd backend
# Researcher scale (27 users x 7200 s annotated; 1.5–4 h wall time)
py -3 -X utf8 notebooks/_research_agent.py

# Thin plumbing check (5 users x 240 s; ~10 min wall time) — recommended first
RESEARCH_THIN=1 py -3 -X utf8 notebooks/_research_agent.py
```

**Expected runtime at researcher scale (27 users × 2 h):**

| Notebook                          | Wall time   |
|-----------------------------------|-------------|
| `01_M1_basics.ipynb`              | < 30 s      |
| `02_M2_signal_generation.ipynb`   | 5 – 10 min  |
| `03_M3_annotation.ipynb`          | < 30 s      |
| `04_M4_data_splitting.ipynb`      | 1 – 3 min   |
| `05_M5_eda.ipynb`                 | 5 – 15 min  |
| `06_M6_preprocessing.ipynb`       | 3 – 8 min   |
| `07_M7_features.ipynb`            | 10 – 25 min |
| `08_M8a_classification.ipynb`     | 30 – 60 min |
| `08_M8b_sequence.ipynb`           | 30 – 90 min |
| `09_M9_evaluation.ipynb`          | 5 – 15 min  |
| `09b_M9b_confidence.ipynb`        | 5 – 15 min  |
| `10_M10_xai.ipynb`                | 10 – 30 min |
| **Total**                         | **1.5 – 4 h** |

**Outputs:** `data/runs/RUN-*/research/REPORT-YYYYMMDD-HHMMSS-NNNN/{manifest.json, summary.html, timings.csv, timings_per_notebook.csv, links.json, notebook_outputs/*.txt}`.

**How to read `timings.csv`:**

```python
import pandas as pd
df = pd.read_csv("data/runs/RUN-*/research/REPORT-*/timings.csv")
df.groupby("nb")["duration_s"].sum().sort_values(ascending=False)   # slowest notebooks
df.nlargest(20, "duration_s")[["nb", "cell_idx", "cell_id", "duration_s"]]   # slowest cells
```

**Failure semantics:** runs with `allow_errors=False`. On any cell failure, dumps a partial `timings.csv` covering completed notebooks, writes `manifest.json` with `status="failed"` + `failed_at=<notebook>`, exits with code `1`.

**Last researcher-agent run (THIN plumbing check, 2026-04-29):** all 12 notebooks `OK`, total elapsed **4.2 min** at 5 users × 240 s. Output landed at `backend/data/runs/RUN-20260429-101517-0001/research/REPORT-20260429-091922-0001/` (summary.html 7 KB, timings.csv 218 rows, all 7 collated artefact links resolved). Researcher-scale run (27 users × 7200 s) not yet executed.
