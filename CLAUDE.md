# CLAUDE.md — Autistic Children: Behavioural Analysis and Prediction (V3)

This file is the single source of truth for AI-assisted development on this codebase. Read it before writing, modifying, or reviewing any code.

---

## Project Overview

**Goal:** End-to-end AI pipeline to predict **emotions and behaviours in autistic children** from physiological signals collected by wrist-worn wearables (Empatica E4 and equivalents).

**Clinical motivation:** Non-verbal and minimally verbal autistic children often cannot verbally communicate internal states — fear, pain, hunger, distress. This pipeline gives caregivers and clinicians a continuous, objective, non-invasive window into those states.

**Version:** V3 — **notebook-first rewrite** of V2.

V2 attempted a fully-packaged backend (Typer CLI + FastAPI per module) before any of the science was settled. V3 is a deliberate pivot: every module ships as a Jupyter notebook with a researcher-facing UI, a sentinel-guarded headless fallback, atomic disk writes, and an end-to-end test. Once the science of a module stabilises, the helpers are lifted into a `backend/<module>/` package — but not before.

---

## Status (as of 2026-04-27)

| Module | Purpose                              | Status                                          |
|--------|--------------------------------------|-------------------------------------------------|
| M1     | Data acquisition (notebook viewer)   | **Delivered** — `01_M1_basics.ipynb`            |
| M2     | Synthetic signal generation          | **Delivered** — `02_M2_signal_generation.ipynb` |
| M3     | Annotation (manual + sheet + folder) | **Delivered** — `03_M3_annotation.ipynb`        |
| M4     | Data splitting                       | **Delivered** — `04_M4_data_splitting.ipynb`    |
| M5     | Exploratory data analysis            | **Delivered** — `05_M5_eda.ipynb`               |
| M6     | Preprocessing                        | **Delivered** — `06_M6_preprocessing.ipynb`     |
| M7     | Feature engineering                  | **Delivered** — `07_M7_features.ipynb`          |
| M8a    | Model training (classification)      | **Delivered** — `08_M8a_classification.ipynb`   |
| M8b    | Model training (sequence prediction) | **Delivered** — `08_M8b_sequence.ipynb`         |
| M9     | Evaluation + HPO recommendations     | **Delivered** — `09_M9_evaluation.ipynb`        |
| M9b    | Confidence + calibration audit       | **Delivered** — `09b_M9b_confidence.ipynb`      |
| M10    | Post-hoc XAI (SHAP + IG)             | **Delivered** — `10_M10_xai.ipynb`              |
| M11    | Real-time simulation                 | Planned                                         |
| M12    | Adaptive learning                    | Planned                                         |

All twelve delivered notebooks pass the headless 12-notebook check (0 errors, 0 unfiltered stderr) and are guarded by end-to-end regression tests.

---

## Technology Stack (current)

| Layer              | Technology                          | Version  |
|--------------------|-------------------------------------|----------|
| Runtime            | Python                              | 3.14.0   |
| Notebooks          | Jupyter / nbformat / nbclient       | 5.10.4 / 0.10.4 |
| Interactive UI     | ipywidgets                          | 8.1.8    |
| Data processing    | numpy, pandas, scipy                | 2.3.5 / 2.3.3 / 1.16.3 |
| Stats / ML         | scikit-learn                        | 1.8.0    |
| Imbalance handling | imbalanced-learn                    | 0.12+    |
| Boosted trees      | xgboost                             | 2.0+     |
| Deep learning      | torch (CPU)                         | 2.2+     |
| Edge export        | onnx + skl2onnx + onnxmltools + onnxruntime | 1.15+ / 1.16+ / 1.12+ / 1.17+ |
| Plotting           | plotly + matplotlib                 | 6.7.0 / 3.10.7 |
| Templating         | jinja2                              | 3.1.6    |
| Word docs          | python-docx                         | latest   |

The Typer CLI / FastAPI / Pydantic / structlog stack from V2 is **not** currently active — those packages will return when M1–M5 are extracted from notebooks into `backend/<module>/` packages.

---

## Repository Structure (actual)

```
Autistic Children_Behavioural Analysis and Prediction/
├── CLAUDE.md                                   # This file
├── README.md
├── pyproject.toml
├── .gitignore
│
├── backend/
│   ├── pyproject.toml
│   ├── notebooks/
│   │   ├── 01_M1_basics.ipynb                  # M1 — viewer + run-folder browse
│   │   ├── 02_M2_signal_generation.ipynb       # M2 — synthetic E4 signals
│   │   ├── 03_M3_annotation.ipynb              # M3 — manual + sheet + folder upload
│   │   ├── 04_M4_data_splitting.ipynb          # M4 — train/val/test split + windowing scaffold
│   │   ├── 05_M5_eda.ipynb                     # M5 — full EDA report (HTML + JSON + CSV)
│   │   ├── 06_M6_preprocessing.ipynb           # M6 — cleaned per-signal overlay + QC report
│   │   ├── 07_M7_features.ipynb                # M7 — windowed feature vectors + sequence task
│   │   ├── 08_M8a_classification.ipynb         # M8a — per-window classifier zoo + FLF/DLF + ONNX
│   │   ├── 08_M8b_sequence.ipynb               # M8b — BiLSTM/GRU 3-min → 1-min multi-label + ONNX
│   │   ├── 09_M9_evaluation.ipynb              # M9 — pipeline replay + test scoring + HPO recipes
│   │   ├── 09b_M9b_confidence.ipynb            # M9b — best-model confidence + calibration + selective prediction
│   │   ├── 10_M10_xai.ipynb                    # M10 — post-hoc XAI (SHAP + Integrated Gradients) for M9b winners
│   │   ├── ERROR_LOG.md                        # Last headless-check status per notebook
│   │   │
│   │   ├── _build_m3_notebook.py               # nbformat one-shot builders (regenerate the .ipynb)
│   │   ├── _build_m4_notebook.py
│   │   ├── _build_m5_notebook.py               # M5 builder part 1 (cells 1-13 + helpers)
│   │   ├── _build_m5_notebook_part2.py         # M5 builder part 2 (cells 14-28)
│   │   ├── _build_m6_notebook.py
│   │   ├── _build_m7_notebook.py
│   │   ├── _build_m8a_notebook.py
│   │   ├── _build_m8b_notebook.py
│   │   ├── _build_m9_notebook.py
│   │   ├── _build_m9b_notebook.py
│   │   ├── _build_m10_notebook.py
│   │   │
│   │   ├── _test_m3_upload.py                  # E2E regression tests
│   │   ├── _test_m3_folder.py
│   │   ├── _test_m4_split.py
│   │   ├── _test_m5_eda.py
│   │   ├── _test_m6_preprocessing.py
│   │   ├── _test_m7_features.py
│   │   ├── _test_m8a_classification.py
│   │   ├── _test_m8b_sequence.py
│   │   ├── _test_m9_evaluation.py
│   │   ├── _test_m9b_confidence.py
│   │   ├── _test_m10_xai.py
│   │   └── _research_agent.py                  # End-to-end driver (M1→M10) at researcher scale
│   │
│   └── data/                                   # gitignored
│       └── runs/
│           └── RUN-YYYYMMDD-HHMMSS-NNNN/       # auto-numbered M1/M2 outputs
│               ├── events.csv                  # M2 event schedule
│               ├── events_m3.csv               # M3 annotation overlay (optional)
│               ├── participants.csv
│               ├── user_001/
│               │   ├── EDA.csv  BVP.csv  IBI.csv  ST.csv  ACC.csv  RR.csv
│               │   ├── combined.csv            # all channels resampled to 64 Hz
│               │   ├── metadata.json
│               │   └── annotated/              # M3 non-destructive overlay (optional)
│               │       ├── combined.csv
│               │       └── metadata.json
│               ├── splits/                     # M4 output (optional)
│               │   └── SPLIT-YYYYMMDD-HHMMSS-NNNN/
│               │       ├── manifest.json
│               │       ├── global/             # 1 multimodal + 6 unimodal views
│               │       └── per_user/           # 6 views × N users
│               ├── eda/                        # M5 output (optional)
│               │   └── EDA-YYYYMMDD-HHMMSS-NNNN/
│               │       ├── manifest.json       # source_tag = "m5_v1"
│               │       ├── report.html         # primary deliverable
│               │       ├── stats/*.json        # 6 files
│               │       ├── tables/*.csv        # 6 files
│               │       └── figures/*.html      # ≥30 standalone interactive figures
│               ├── user_001/features/          # M7 output (optional, per-user overlay)
│               │   └── FE-YYYYMMDD-HHMMSS-NNNN/
│               │       ├── manifest.json       # source_tag = "m7_v1"
│               │       ├── features_15s.parquet
│               │       ├── features_30s.parquet
│               │       ├── feature_dict.csv    # name, signal, family, modality, live_safe
│               │       ├── feature_report.html # primary deliverable
│               │       ├── selection/{importance,correlation,drop_redundant,selected_features,feature_decisions}_{15,30}s.*
│               │       ├── fusion/feature_level_{15,30}s.parquet + decision_level_inputs_{15,30}s/*.parquet
│               │       ├── sequence_3min/sequences_{15,30}s.npz  # 3-min lookback → 1-min horizon
│               │       └── figures/*.html
│               └── models/                     # M8 output (optional, per-run overlay)
│                   ├── M8A-YYYYMMDD-HHMMSS-NNNN/  # M8a classification training
│                   │   ├── manifest.json       # source_tag = "m8a_v1", smote.{strategy, per_fold_stats}
│                   │   ├── classifiers/
│                   │   │   ├── feature_level/<family>/<W>s/{model.joblib, metrics.json, hpo_results.csv}
│                   │   │   ├── decision_level/<family>/<W>s/{per_modality/<mod>.joblib, combiner.joblib, metrics.json}
│                   │   │   └── per_modality_baseline/<family>/<W>s/<mod>/{model.joblib, metrics.json}
│                   │   ├── edge_exports/      # ONNX + size_latency.csv + equivalence.json
│                   │   ├── comparison_report.html
│                   │   ├── figures/*.html
│                   │   └── qc.json            # class_balance per partition, n_train/val/test
│                   └── M8B-YYYYMMDD-HHMMSS-NNNN/  # M8b sequence prediction (PyTorch)
│                       ├── manifest.json       # source_tag = "m8b_v1", architectures, best_hparams_per_arch
│                       ├── sequence_models/<arch>/<W>s/{best.pt, training_curves.csv, metrics.json, hpo_runs.csv}
│                       ├── edge_exports/      # ONNX (+ optional int8) + size_latency.csv + equivalence.json
│                       ├── comparison_report.html
│                       ├── figures/*.html
│                       └── qc.json            # n_sequences_per_window, archs, n_users_eligible
│           ├── eval/                          # M9 output (optional, per-run overlay)
│           │   └── M9-YYYYMMDD-HHMMSS-NNNN/
│           │       ├── manifest.json           # source_tag = "m9_v1", source_run, m8a_id, m8b_id
│           │       ├── evaluation_report.html  # primary deliverable (test ranking + fairness + HPO)
│           │       ├── m8a_test_metrics/<family>_<strategy>_<W>s.json  # dual-key
│           │       ├── m8b_test_metrics/<arch>_<W>s.json
│           │       ├── comparison/{ranking,flf_vs_dlf,family_vs_family}_<W>s.csv + arch_comparison.csv
│           │       ├── fairness/<demographic>__<model_id>.csv + summary.json
│           │       ├── hpo_recommendations/<model_id>.json + summary.md
│           │       ├── figures/*.html
│           │       └── qc.json                 # n_test_users, n_test_rows_per_window, demographics_balance
│           ├── confidence/                    # M9b output (optional, per-run overlay)
│           │   └── M9B-YYYYMMDD-HHMMSS-NNNN/
│           │       ├── manifest.json           # source_tag = "m9b_v1", source_run, m9_id, m8a_id, m8b_id, best_models, top_k
│           │       ├── confidence_report.html  # primary deliverable (calibration + selective prediction)
│           │       ├── best_models.json        # rank=1 winner per (window, kind) pulled from M9 rankings
│           │       ├── predictions/<best>.parquet              # uid, t_start/t_anchor, partition, y_true, y_pred, top1, margin, entropy, p_<class>×13
│           │       ├── confidence/summary_<best>.json          # dual-key per-row top-1 / margin / entropy stats
│           │       ├── calibration/{metrics,reliability}_<best>.{json,csv}  # ECE, MCE, Brier, NLL, reliability bins
│           │       ├── coverage/{risk_coverage,aurc}_<best>.{csv,json}      # risk-coverage curve + AURC + selective_acc@{0.5,0.7,0.9}
│           │       ├── per_class/confidence_<best>.csv         # per-emotion mean top-1, std, frac_high_conf, over_confident_flag
│           │       ├── per_demographic/<field>__<best>.csv + summary.json   # per-slice ECE + disparate-confidence flag
│           │       ├── recommendations/calibration_<best>.json + summary.md  # method ∈ {none, platt, isotonic, temperature, per_slice_platt}
│           │       ├── fitted_calibrators/<best>.joblib        # only when M9B_FIT_CALIBRATOR=True
│           │       ├── figures/*.html
│           │       └── qc.json                 # n_test_rows_per_model, best_model_ids, eligibility_flags
│           ├── research/                       # Researcher-agent output (optional, per-run overlay)
│           │   └── REPORT-YYYYMMDD-HHMMSS-NNNN/
│           │       ├── manifest.json           # source_tag = "research_v1", n_users, duration_s, seed, total_elapsed_s, packages, host
│           │       ├── summary.html            # primary deliverable: navigable index linking every M-module artefact
│           │       ├── timings.csv             # one row per (notebook, cell): nb, cell_idx, cell_id, duration_s, status
│           │       ├── timings_per_notebook.csv # one row per notebook: nb, n_cells, duration_s, status, started_at
│           │       ├── links.json              # dual-key {machine, display} for every collated artefact
│           │       └── notebook_outputs/*.txt  # per-notebook captured stdout/stderr (truncated to 100 KB)
│           └── xai/                            # M10 output (optional, per-run overlay)
│               └── M10-YYYYMMDD-HHMMSS-NNNN/
│                   ├── manifest.json           # source_tag = "m10_v1", source_run, m9b_id, m9_id, m8a_id, m8b_id, best_models, top_k, ig_n_steps
│                   ├── xai_report.html         # primary deliverable (per-class drivers + modality rollup + waterfalls + heatmaps + flags)
│                   ├── best_models.json        # mirrored from M9b for traceability
│                   ├── attributions/m8a_<best>.parquet + m8b_<best>.parquet      # per-row × per-feature attributions (M8b is long-form attr_t<step>_<feature>)
│                   ├── global/feature_importance_<best>.csv + modality_rollup_<best>.csv + per_class_drivers_<best>.json  # dual-key per emotion
│                   ├── local/samples_<best>.csv + explanation_<best>__row<id>.json  # top drivers + waterfall data per chosen row
│                   ├── temporal/time_step_importance_<best>.csv + heatmap_<best>__row<id>.csv  # M8b only
│                   ├── per_demographic/attribution_<field>__<best>.csv + summary.json  # per-slice top-10 + Jaccard < 0.5 disparate-attribution flag
│                   ├── flags/interpretability_<best>.json + summary.md  # 6 rules: single_feature_dominance / non_physio_feature / modality_imbalance / sequence_recency_bias / disparate_attribution / attribution_disagrees_with_pred
│                   ├── figures/*.html
│                   └── qc.json                 # n_background, n_explain_global, attribution_method_per_model, ig_n_steps, elapsed_s_per_model
│
├── docs/
│   ├── M5_Test_Breakdown.docx                  # generated researcher reference
│   ├── M1_plan.md                              # backfilled retrospective plan
│   ├── M2_plan.md                              # backfilled retrospective plan
│   ├── M3_plan.md                              # durable copy of M3 plan
│   ├── M4_plan.md                              # backfilled retrospective plan
│   ├── M5_plan.md                              # backfilled retrospective plan
│   ├── M6_plan.md                              # backfilled retrospective plan
│   ├── M7_plan.md                              # backfilled retrospective plan
│   ├── M8_plan.md                              # durable copy of M8 plan
│   ├── M9_plan.md                              # durable copy of M9 plan
│   ├── M9b_plan.md                             # durable copy of M9b plan
│   ├── M10_plan.md                             # durable copy of M10 plan
│   └── research_agent.md                       # Researcher-agent usage doc (one-pager)
│
├── scripts/
│   └── build_test_breakdown_doc.py             # builds M5_Test_Breakdown.docx
│
└── frontend/                                   # Next.js shell (parked while M-modules stabilise)
```

---

## Architecture: Notebook-First

Every M-module is delivered as a Jupyter notebook. Each notebook follows the same skeleton, refined module-by-module:

```
1.  md-intro             # what this module produces / consumes; links to ERROR_LOG.md
2.  code-setup           # imports, RUNS_ROOT, constants, sentinel defaults
3.  md-design            # the 8 sections / output layout / contracts
4.  code-helpers-*       # pure functions + inline self-tests at the bottom of the cell
...
N-3. code-menu           # ipywidgets researcher UI
N-2. code-menu-fallback  # sentinel-guarded headless fallback (sets MN_SKIPPED)
N-1. code-finalise       # pure-function run_<module>(...) + atomic writes
N.   code-verify         # re-reads everything from disk and asserts the contract
```

This skeleton produces six properties every module shares:

1. **Interactive in VS Code / Jupyter.** Researchers see widgets, dropdowns, and inline plotly figures.
2. **Headless-clean.** When run through `nbclient` with no UI, the menu-fallback cell either picks a sensible default or sets `MN_SKIPPED = True` and every downstream cell becomes a no-op. Zero errors, zero stderr.
3. **Atomically written.** Every output file is written via `.tmp` + `os.replace`. A crashed run never leaves a half-written CSV or HTML.
4. **Auto-numbered.** Output IDs are `<MODULE>-YYYYMMDD-HHMMSS-NNNN`. Existing outputs are never overwritten.
5. **Pure-function core.** All real work happens in a `run_<module>(...)` function that takes dicts/DataFrames as arguments. Widgets only set globals. This makes the e2e test a single function call.
6. **Verified end-to-end.** A `_test_<module>*.py` script clones a fixture, executes the notebook headlessly with a `code-test-override` cell injected after `code-menu`, then re-reads every artefact from disk and asserts the contract.

---

## Module Reference

### M1 — Data Acquisition viewer (`01_M1_basics.ipynb`)

**Purpose:** Inspect runs already on disk. Lists `data/runs/`, picks a run, summarises per-user metadata, plots signal traces.

**Output:** No new artefacts — read-only.

---

### M2 — Synthetic Signal Generation (`02_M2_signal_generation.ipynb`)

**Purpose:** Generate realistic per-user E4-style traces with optional emotion event labels.

**Pipeline (12 cells):** menu → user-profile → event scheduler → baseline signals → event-conditioned response + noise → SQI annotation → atomic CSV / metadata write → 3D plotly waterfall preview.

**Output:** `data/runs/RUN-*/` with per-user `EDA.csv` / `BVP.csv` / `IBI.csv` / `ST.csv` / `ACC.csv` / `RR.csv` / `combined.csv` (64 Hz) / `metadata.json`, plus run-root `events.csv` and `participants.csv`.

**Headless fallback:** runs with `n_users=2`, `duration_s=240`, `seed=42`, `--annotated` if no menu choice was made.

---

### M3 — Annotation (`03_M3_annotation.ipynb`)

**Purpose:** Apply emotion / behaviour labels to a previously-acquired run. **Non-destructive** — labels are written to `<run>/user_XXX/annotated/` and `<run>/events_m3.csv`; the original CSVs and metadata are never mutated.

**Three annotation sources** (radio-switched):
- **Manual entry** — emotion dropdown + start_s / end_s + Add button.
- **Sheet upload** — `widgets.FileUpload(accept=".csv,.xlsx")` + Process. Validates all-or-nothing per file. `.xlsx` requires `openpyxl`.
- **Folder bulk upload** — Text(folder path) + Scan + Process-all. Walks the folder, matches each filename to an eligible `user_id` via the rule *"uid appears in the file stem with a non-alphanumeric separator (or string edge) on each side"* (so `user_001.csv`, `user_001_events.csv`, and `2026-04-20_user_001-jojo.xlsx` all match `user_001`; `user_0011.csv` does not — digit boundary). Per-file validation is all-or-nothing, but per-folder validation is partial-success — one bad sheet doesn't block another researcher's good sheet. Two files matching the same uid: alphabetically-first wins, the rest report `duplicate`.

**Output:** `<run>/user_XXX/annotated/{combined.csv, metadata.json}` (with `is_annotated=True`) and run-root `events_m3.csv`.

**Inline self-tests in `code-helpers`:** `parse_event_sheet` ×3, `_match_filename_to_uid` ×5, `parse_event_folder` ×1.

**E2E tests:** [`_test_m3_upload.py`](backend/notebooks/_test_m3_upload.py), [`_test_m3_folder.py`](backend/notebooks/_test_m3_folder.py).

---

### M4 — Data Splitting (`04_M4_data_splitting.ipynb`)

**Purpose:** Partition annotated runs into train / val / test for both global and per-user views, scaffold a sliding-window producer for downstream feature engineering.

**Eligibility gate:** requires `>= MIN_USERS_FOR_GLOBAL` (= 5) annotated users. Headless fallback sets `M4_SKIPPED = True` if no run qualifies, and every downstream cell becomes a no-op. Interactive users get a loud `RuntimeError` if they explicitly pick a thin run.

**Output layout:**
```
<run>/splits/SPLIT-YYYYMMDD-HHMMSS-NNNN/
  manifest.json               # source_run, source_tag="m4_v1", strategy, windowing, eligible_users
  global/
    multimodal/{train,val,test}.csv + manifest.json
    EDA/   BVP/   IBI/   ST/   ACC/   RR/  ... (one folder per signal)
  per_user/
    user_001/multimodal/...   # 7 views per user (1 multimodal + 6 unimodal)
    user_002/...
```

**Strategies:** `random` (default) and `stratified` (scaffolded — emits a documented `UserWarning` until fully implemented).

**Windowing:** `WindowConfig(enabled, window_s, stride_s, label_strategy)` is recorded in every view manifest as `windowing.status="scaffolded"`.

**E2E test:** [`_test_m4_split.py`](backend/notebooks/_test_m4_split.py) builds a 6-user fixture, runs the splitter twice (random + stratified), asserts row conservation, view counts, and disjoint by-user split.

---

### M5 — Exploratory Data Analysis (`05_M5_eda.ipynb`)

**Purpose:** Read-only audit of an annotated run — descriptive + bivariate + correlation + multivariate + temporal + qualitative analyses, producing a self-contained interactive HTML report plus structured JSON for downstream consumption.

**8 analytical sections:** Univariate, Bivariate (signal × emotion + signal × demographic), Multivariate / Correlation, Temporal (drift, PSD, post-event recovery, baseline drift), Qualitative narratives, Per-user deep dives, Per-emotion deep dives, Statistical-test catalogue.

**User-confirmed scope choices** (from the M5 plan):
- t-SNE included; ETA, spectrograms, ADF stationarity, UMAP deferred.
- **Both** per-user and per-emotion full sections, with sticky-TOC anchor links.
- **Both** `{machine, display}` dual-key JSON for every metric.
- **Required:** post-event recovery (§D5), sustained shift (§D6), baseline-drift cadence (§D7).

**Output layout:**
```
<run>/eda/EDA-YYYYMMDD-HHMMSS-NNNN/
  manifest.json               # source_tag="m5_v1", source_run, packages, config, seed, eligible_users
  report.html                 # primary deliverable (~4 MB, plotly via cdn)
  stats/
    descriptive.json          bivariate.json        correlations.json
    temporal.json             recovery.json         quality_flags.json
  tables/
    label_balance.csv         demographic_balance.csv   per_user_summary.csv
    event_index.csv           event_recovery.csv        baseline_drift.csv
  figures/                    # ≥30 standalone interactive .html files for iframe embedding
    timeline_user_*.html      box_*.html      kde_*.html      psd_*.html
    recovery_cdf_*.html       correlation_heatmap.html
    pca_biplot.html           tsne_embedding.html
    sunburst_categories.html  sankey_emotion_transitions.html
    demographic_balance.html  health_gauge_user_*.html
```

**Dual-key JSON contract:** every numeric metric is written as `{"machine": <raw float/int>, "display": "<formatted string with units>"}`. Downstream code reads `.machine`; the HTML report and human-facing surfaces read `.display`.

**Statistical-test catalogue** (full breakdown in [`docs/M5_Test_Breakdown.docx`](docs/M5_Test_Breakdown.docx)):

| # | Test                                       | Effect size            | scipy / sklearn |
|---|--------------------------------------------|------------------------|-----------------|
| 1 | Shapiro–Wilk normality                     | —                      | `scipy.stats.shapiro` |
| 2 | Chi² goodness-of-fit (label balance)       | Cramér's V             | `scipy.stats.chisquare` |
| 3 | Chi² independence (demographic × emotion)  | Cramér's V             | `scipy.stats.chi2_contingency` |
| 4 | Kruskal–Wallis (signal × emotion)          | η²                     | `scipy.stats.kruskal` |
| 5 | Mann–Whitney U pairwise emotions           | rank-biserial r        | `scipy.stats.mannwhitneyu` |
| 6 | Levene variance equality                   | —                      | `scipy.stats.levene` |
| 7 | KS two-sample (signal × demographic)       | Cliff's δ (vectorised) | `scipy.stats.ks_2samp` |
| 8 | Pearson r (signal × signal)                | r + 95 % CI            | `scipy.stats.pearsonr` |
| 9 | Spearman ρ (signal × signal)               | ρ                      | `scipy.stats.spearmanr` |
| 10| Mutual information                         | MI (nats)              | `sklearn.feature_selection.mutual_info_regression` |
| 11| KW on recovery_time_s across emotions      | η²                     | `scipy.stats.kruskal` |
| 12| MWU on late_shift (sustained shift)        | rank-biserial r        | `scipy.stats.mannwhitneyu` |
| 13| Levene drift gate (5-min windows)          | —                      | `scipy.stats.levene` |
| 14| Benjamini–Hochberg FDR correction          | yields q-values        | `scipy.stats.false_discovery_control` |

Recovery dynamics: pre-event median + MAD baseline → walk forward → first time the rolling 5 s median returns to within `k × MAD` and stays there ≥ 10 s. Status classifier: `recovered` / `elevated_persistent` / `depressed_persistent` / `oscillating` / `non_recovered`.

Baseline drift: sliding 5-min windows; re-baseline trigger fires only when median drift > `k_drift × MAD_anchor` **AND** Levene's variance test rejects equality at p < 0.05.

**E2E test:** [`_test_m5_eda.py`](backend/notebooks/_test_m5_eda.py).

---

## Conventions every notebook follows

### 1. Researcher menu (ipywidgets)
A single `code-menu` cell builds a `widgets.VBox` with the run dropdown, an advanced-options accordion, and Run / Skip buttons. Widget callbacks set module-level globals (`M5_RUN_ID`, `M5_ENABLE_TSNE`, etc.) — they never call the analysis directly.

### 2. Sentinel-guarded headless fallback
The cell immediately after `code-menu` checks `globals().get("MN_MODE")`. If `None` (i.e. the menu cell ran without a Run-button click — the headless case), it picks a sensible default *or* sets `MN_SKIPPED = True`. Every downstream cell starts with `if globals().get("MN_SKIPPED"): return` (or equivalent), so the whole notebook becomes a no-op when there's nothing to do. This keeps the headless 5-notebook check zero-error / zero-stderr regardless of what's on disk.

### 3. Atomic disk writes
```python
tmp = path.with_suffix(path.suffix + ".tmp")
tmp.write_text(payload)
os.replace(tmp, path)
```
Used for every JSON, CSV, and HTML write. A crashed kernel never leaves a half-written file.

### 4. Auto-numbered output IDs
Pattern: `<MODULE>-YYYYMMDD-HHMMSS-NNNN`. The `-NNNN` suffix is incremented until a free name is found, so two researchers running the same module within the same second still get distinct folders.

### 5. Pure-function `run_<module>(...)` core
The `code-finalise` cell wraps all real work in a single function that takes dicts / DataFrames as arguments and returns the manifest dict. Widgets call this function with their selections; the e2e test calls it directly. No widget logic ever appears in the analytical core.

### 6. Dual-key `{machine, display}` JSON (M5 onwards)
Every metric M5 emits is written as `{"machine": <raw>, "display": "<formatted>"}`. Downstream automation reads `.machine`; the HTML report and any human-facing surface reads `.display` without re-formatting. This avoids the trap where two different consumers format the same number differently.

### 7. One-shot nbformat builders
Every `.ipynb` is regenerated from a Python builder script (`_build_<module>_notebook.py`). Reviewing notebooks as Python source is far cleaner than reviewing JSON diffs. To edit a notebook: edit the builder, re-run it, commit the regenerated `.ipynb` alongside the builder change.

### 8. Inline self-tests at the bottom of `code-helpers*`
Helper cells end with a block of `assert` statements covering the helper's edge cases. Because these run at notebook execution time, a regression fails the headless check rather than waiting for a researcher to spot a bad number weeks later.

---

## Physiological Signals

All modules operate on six wearable modalities from Empatica E4 / EmbracePlus / equivalent. RR is derived on-device by modern wearables (or post-hoc from BVP/PPG on the E4).

| Signal      | Full Name                  | Sample Rate | Unit | Range         |
|-------------|----------------------------|-------------|------|---------------|
| EDA         | Electrodermal Activity     | 4 Hz        | µS   | 0.01–30.0     |
| BVP         | Blood Volume Pulse (PPG)   | 64 Hz       | nT   | −300 to +300  |
| IBI         | Inter-Beat Interval        | Event-based | ms   | 300–1500      |
| ST          | Skin Temperature           | 4 Hz        | °C   | 25.0–40.0     |
| ACC_X/Y/Z   | 3-Axis Accelerometer       | 32 Hz       | g    | −4.0 to +4.0  |
| RR          | Respiratory Rate           | 1 Hz        | brpm | 10–40         |

**Canonical CSV column names:** `timestamp_s`, `EDA_uS`, `BVP_nT`, `IBI_ms`, `ST_degC`, `ACC_X_g`, `ACC_Y_g`, `ACC_Z_g`, `RR_brpm`, `target_label`, `event_id`, `category`, `sqi`.

---

## Target States (10 + 3)

| Group              | States                                                           |
|--------------------|------------------------------------------------------------------|
| Affective emotions | Happy, Anger, Fear, Disgust, Sad, Surprise                       |
| Physiological need | Hunger, Thirst, Toilet, Tired                                    |
| Behavioural        | SIB (Self-Injurious Behaviour), ATO (Aggression Towards Others), GAB (General Agitated Behaviour) |

`EMOTION_COLORS` and `EMOTION_PROFILES` are duplicated verbatim across M2/M3/M4/M5. **TODO:** lift into `backend/core/constants.py` once the science of all five modules is stable (separate PR — do not ship until M5 is field-tested).

---

## Participant Demographics

| Field             | Values                                  | Distribution            |
|-------------------|-----------------------------------------|-------------------------|
| `age`             | 5–15 years                              | Uniform                 |
| `gender`          | Male / Female / Non-binary              | 75 % / 22 % / 3 %       |
| `ethnicity`       | 5 categories                            | UK population-weighted  |
| `autism_severity` | Low / Medium / Severe (DSM-5 L1/L2/L3)  | per source distribution |
| `verbal_status`   | Verbal / Minimally verbal / Non-verbal  | 55 % / 25 % / 20 %      |
| `comorbidity`     | Yes / No                                | 70 % / 30 %             |

**Severity → reactivity multiplier on EDA / HR (M2):** `Low = 1.0×`, `Medium = 1.3×`, `Severe = 1.6×`.

---

## Testing Strategy

Three layers, all of which must be green before any commit:

### Layer 1 — Inline self-tests in `code-helpers*`
Run automatically every time the notebook executes. A regression fails the cell loudly with an `AssertionError`, which fails the headless check.

### Layer 2 — Per-notebook end-to-end tests
Each `_test_<module>*.py`:
1. Builds a fixture by cloning a real run into a throwaway folder.
2. Reads the notebook with `nbformat`.
3. Inserts a `code-test-override` cell after `code-menu` pinning module globals (run-id, seed, toggles) so the test's behaviour is deterministic regardless of what's on disk.
4. Executes via `nbclient.NotebookClient(..., timeout=600, allow_errors=True)`.
5. Re-reads every output artefact from disk and asserts the contract documented in the plan.
6. Cleans up the fixture in a `finally:` block.

### Layer 3 — Headless 12-notebook check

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
                text = o.text.strip(); low = text.lower()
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
Last result (2026-04-27): all twelve notebooks `OK`. Status is recorded in [`backend/notebooks/ERROR_LOG.md`](backend/notebooks/ERROR_LOG.md).

---

## Common Commands

```bash
# Headless 12-notebook check (see Testing Strategy above for full snippet)

# Run a single end-to-end test
cd backend
py -3 -X utf8 notebooks/_test_m5_eda.py

# Regenerate a notebook from its builder
cd backend
py -3 -X utf8 notebooks/_build_m5_notebook_part2.py    # writes 05_M5_eda.ipynb

# Rebuild the Word test-breakdown reference
py -3 -X utf8 scripts/build_test_breakdown_doc.py      # writes docs/M5_Test_Breakdown.docx

# Generate fresh M2 data interactively
# Open backend/notebooks/02_M2_signal_generation.ipynb in VS Code, click Run All

# Researcher agent: end-to-end driver at researcher scale (27 users x 7200 s; 1.5–4 h)
cd backend
py -3 -X utf8 notebooks/_research_agent.py
# Thin plumbing check (~10 min) before committing to a long run:
RESEARCH_THIN=1 py -3 -X utf8 notebooks/_research_agent.py
# See docs/research_agent.md for the full one-pager.
```

Windows note: this codebase uses the `py -3` launcher for Python 3.14, with `-X utf8` to prevent cp1252 encoding errors when reading notebook source containing emoji or non-ASCII characters. Plain `python` may bind to the wrong installation in some shells (e.g. WSL bash sees a stub).

---

## Planned Modules (M11 – M12)

The original V2 plan listed CLI / API surfaces for these. They will be built notebook-first under V3 — same skeleton, same six properties, same e2e-test pattern. The CLI / FastAPI surface returns once a module's science is stable.

| Module | Purpose              | Notes                                                                                                                                               |
|--------|----------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------|
| M11    | Real-time simulation | Replay of M1 packets through M7's `compute_features_window` + the trained model. 3-min lookback → 1-min horizon consumer of `sequence_3min/*.npz`.  |
| M12    | Adaptive learning    | Drift detection; rollback to checkpoints.                                                                                                           |

---

## Development Principles

These principles are non-negotiable. Any code review or AI-assisted edit must check them.

1. **Every number has a provenance trail.** Traceable from raw sensor to prediction.
2. **Determinism is non-negotiable.** Same input + same seed → bit-identical output.
3. **Fail loudly on physiological implausibility.** Never clamp and continue silently.
4. **Defend the vulnerable population.** Validate per demographic subgroup.
5. **Separate what you know from what you infer.** Raw / cleaned / features / predictions are different categories — never mix them in the same DataFrame column.
6. **Code review must verify numerical correctness.** Check filter stability, boundary effects, NaN propagation. **Always report effect sizes alongside p-values.**
7. **Design for the audit.** Structure outputs so a reviewer can understand without running code. The HTML report, the JSON files, and the CSV tables are all part of the audit trail.

### V3-specific additions

8. **Notebook-first, package later.** Do not lift helpers into `backend/core/` until at least two modules consume them and the API has stabilised.
9. **Atomic writes only.** No code may use `path.write_text(...)` without a `.tmp` + `os.replace` pair. A crashed run must never leave a half-written artefact.
10. **Headless-clean is mandatory.** A notebook that fails the headless 5-notebook check cannot be merged. UserWarning / DeprecationWarning / RuntimeWarning stderr is allowed; runtime errors are not.
11. **Pure-function core, widget shell.** All real work lives in `run_<module>(...)`. Widgets only set globals. The e2e test calls `run_<module>(...)` directly.
12. **One-shot builders only.** Notebooks are regenerated from `_build_*.py` scripts. Hand-editing a `.ipynb` is forbidden — always edit the builder.

---

## Glossary

| Term            | Definition                                                       |
|-----------------|------------------------------------------------------------------|
| EDA             | Electrodermal Activity — skin conductance                        |
| SCL             | Skin Conductance Level — tonic EDA component                     |
| SCR             | Skin Conductance Response — phasic EDA component                 |
| BVP             | Blood Volume Pulse — PPG signal                                  |
| IBI             | Inter-Beat Interval — ms between heartbeats                      |
| HRV             | Heart Rate Variability                                           |
| ST              | Skin Temperature — wrist peripheral                              |
| ACC             | Accelerometer — 3-axis wrist motion                              |
| RR              | Respiratory Rate — breaths per minute                            |
| SQI             | Signal Quality Index — 0–1 per window                            |
| MAD             | Median Absolute Deviation — robust scale estimator               |
| BH-FDR          | Benjamini–Hochberg False Discovery Rate correction               |
| ASD             | Autism Spectrum Disorder                                         |
| SIB             | Self-Injurious Behaviour                                         |
| ATO             | Aggression Towards Others                                        |
| GAB             | General Agitated Behaviour                                       |
| Sentinel        | The `MN_SKIPPED = True` flag every notebook sets when its inputs are missing or the researcher chooses Skip. |
| Dual-key JSON   | The `{"machine": <raw>, "display": "<formatted>"}` contract for every metric M5 emits. |

---

## Quick reference: what to read before you edit

- Editing M3 / M4 / M5 logic → read the corresponding `_build_<module>_notebook*.py`, **never the `.ipynb` directly**.
- Adding a new statistical test to M5 → read [`docs/M5_Test_Breakdown.docx`](docs/M5_Test_Breakdown.docx) for the existing catalogue, then add the test in `_build_m5_notebook.py` `code-helpers-stats` (with inline self-tests) and surface it in `_build_m5_notebook_part2.py` `code-tests`.
- Adding a new figure to the M5 report → add the builder to `_build_m5_notebook.py` `code-helpers-viz`, register it in `code-finalise`'s figure-write loop, embed it in the jinja2 template in `code-helpers-report`.
- Touching the test infrastructure → run all four `_test_*.py` scripts before committing; they each take 5–60 s.
- Diagnosing a notebook failure → read [`backend/notebooks/ERROR_LOG.md`](backend/notebooks/ERROR_LOG.md) for the last known-good per-cell status and the reproduction snippet.
