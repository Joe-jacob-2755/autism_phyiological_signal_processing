# Plan — M8 Model Training (split into M8a classification + M8b sequence)

## Context

M7 ships cleaned feature outputs: per-window `features_<W>s.parquet` with a string `target_label`, fusion-ready blocks in `fusion/feature_level_<W>s.parquet` and `fusion/decision_level_inputs_<W>s/<modality>.parquet`, and 3-minute-lookback sequences in `sequence_3min/sequences_<W>s.npz` (`X`, `y_now`, `y_next1min`, `uid`, `t_anchor`, `partition`). M4 partitions `train/val/test` by user and M7 inherits them into every output row.

M8 converts those features into **two distinct model families**, driven by the user's brief:

1. **Classification** (M8a): per-window feature vector → single emotion/behaviour label. Used in M10 to score each incoming packet against the researcher's trained "what is this child feeling right now" model.
2. **Sequence prediction** (M8b): 3-min lookback of per-window feature vectors → per-emotion probability of occurrence in the next 1 minute (multi-label binary over the 13 states). Matches the user brief "predict occurrence in next one minute, window shifting every 15 seconds."

Both are constrained by the same non-negotiable: **final model runs on a mobile phone**. That means size budget (< 50 MB, ideally < 10 MB), latency budget (< 100 ms per window on a mid-range ARM CPU), and a portable export format (ONNX as default — works on Android via ORT Mobile, iOS via Core ML conversion, and in the V3 frontend via onnxruntime-web if we ever lift the React shell off the shelf).

A second constraint is **academic comparability**: feature-level fusion vs decision-level fusion must both be trained on the same data with the same metric harness so the final report can show whether concatenating signals into one model beats per-signal models + a decision combiner.

**Why split M8 into two notebooks?** The stacks are disjoint: classification is sklearn + XGBoost + joblib pickles; sequence prediction is PyTorch + ONNX export. One notebook per family keeps each under ~28 cells, keeps the test harness fast per-notebook, and lets M8a ship before M8b is finished if priorities shift.

## Decisions confirmed with user

1. **Notebook split: two notebooks** — `08_M8a_classification.ipynb` + `08_M8b_sequence.ipynb`. Cleaner stacks (sklearn vs PyTorch), faster per-notebook tests, can ship independently. Headless check grows 7 → 9 notebooks.
2. **Unsupervised scope: genuine unsupervised only** (no KNN). Three methods: **KMeans**, **Gaussian Mixture Model**, **Isolation Forest** — each adapted to multi-class via a cluster-then-majority-label or one-vs-rest wrapper. KNN is dropped entirely.
3. **New dependencies: yes, and SMOTE gets promoted to its own first-class module.** Rather than a one-line Pipeline step, imbalance handling ships as a dedicated helper cell with its own menu toggle, per-strategy variants (SMOTE / BorderlineSMOTE / ADASYN / RandomOverSampler), before/after class-balance logging, and inline self-tests. The helper lives in `code-helpers-smote`, is used leakage-safely inside the CV fold, and is off by default (must be explicitly opted into).

## Inputs (what's on disk from M7)

- `RUN-*/user_XXX/features/FE-*/fusion/feature_level_<W>s.parquet` — aux cols `uid, t_start, t_end, target_label (str), event_id, category, partition` + selected features concatenated across all signals
- `RUN-*/user_XXX/features/FE-*/fusion/decision_level_inputs_<W>s/<modality>.parquet` — one file per modality (`EDA`, `BVP_IBI`, `ST`, `ACC`, `RR`, `cross`), same aux cols + that modality's selected features only
- `RUN-*/user_XXX/features/FE-*/sequence_3min/sequences_<W>s.npz` — `X.shape = (n, 12 or 6, n_feats)`, `y_now.shape = (n, 13)`, `y_next1min.shape = (n, 13)`, `uid`, `t_anchor`, `partition`
- `RUN-*/user_XXX/features/FE-*/selection/selected_features_<W>s.json` — training-partition feature set used to build fusion + sequences
- `RUN-*/splits/SPLIT-*/manifest.json` — authoritative `global.users.{train,val,test}` map. Source of truth for all partitioning; read via the same code path M7 uses (`_build_m7_notebook.py` lines 1639–1658)

## 13 target states (from M7 `EMOTION_LABELS`)

```python
EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                  "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]
```

Classification: single-label multi-class (`target_label` string → class id). Sequence prediction: multi-label binary 13-dim Bernoulli (`y_next1min`, any emotion occurring in the 60 s horizon).

---

## M8a — Classification (`08_M8a_classification.ipynb`)

### Design — model menu

| Family                  | Class                                   | Hyperparameter ranges (RandomizedSearchCV) |
|-------------------------|-----------------------------------------|--------------------------------------------|
| Decision Tree           | `DecisionTreeClassifier`                | `max_depth ∈ [None, 5, 10, 20]`, `min_samples_split ∈ [2, 5, 10]`, `class_weight="balanced"` |
| Random Forest           | `RandomForestClassifier`                | `n_estimators ∈ [100, 200, 500]`, `max_depth ∈ [None, 10, 20]`, `min_samples_leaf ∈ [1, 2, 5]`, `class_weight="balanced"` |
| SVM                     | `SVC(probability=True)`                 | `kernel ∈ ["rbf", "linear"]`, `C ∈ logspace(-2, 2, 5)`, `gamma ∈ ["scale", "auto"]` |
| Logistic Regression     | `LogisticRegression(multi_class="multinomial")` | `C ∈ logspace(-2, 2, 5)`, `penalty ∈ ["l2", "l1"]` (l1 requires solver="saga"), `class_weight="balanced"` |
| XGBoost                 | `XGBClassifier`                         | `n_estimators ∈ [100, 300, 500]`, `max_depth ∈ [3, 6, 10]`, `learning_rate ∈ [0.01, 0.05, 0.1]`, `subsample ∈ [0.7, 1.0]` |
| KMeans cluster+label    | `Pipeline([StandardScaler, KMeans(n_clusters=k) → cluster→majority_label mapper])` | `n_clusters ∈ [13, 26, 39]` (1×, 2×, 3× classes), `n_init ∈ [10, 20]`, `max_iter ∈ [300, 500]` |
| GMM cluster+label       | `Pipeline([StandardScaler, GaussianMixture(n_components=k) → component→majority_label])` | `n_components ∈ [13, 26]`, `covariance_type ∈ ["full", "diag"]`, `reg_covar ∈ [1e-6, 1e-4]` |
| Isolation Forest OvR    | `OneVsRestIsolationForest` — fit 13 per-class `IsolationForest` models on that class's training rows only; at inference, compute decision_function for each and `argmax` | `n_estimators ∈ [100, 200]`, `contamination ∈ ["auto", 0.1]`, `max_samples ∈ ["auto", 256]` |

Unsupervised branch design:
- **KMeans / GMM** — fit on unlabelled train features, then assign each cluster to the majority label of its training members ("cluster-then-label" baseline, the standard academic comparison). Allowing `k > 13` lets a single class be represented by multiple clusters — often improves over strict 13-cluster fits.
- **Isolation Forest OvR** — one anomaly detector per class, fit on only that class's training rows; the class whose detector returns the highest inlier score wins. Treats each emotion as a "normal distribution" and everything else as outliers. Valid one-class-ensemble baseline from the anomaly-detection literature; handled in a thin `OneVsRestIsolationForest` wrapper (code-helpers-unsupervised).
- All three are wrapped to expose `.predict` and `.predict_proba` (KMeans/GMM via soft cluster membership × majority-label matrix; IF-OvR via softmax over decision scores) so they plug into the same metrics and ONNX export harness.

### Three training strategies per family (the research arm)

For every family, M8a trains three variants and records metrics for each:

1. **Feature-level fusion (FLF)** — one model on `fusion/feature_level_<W>s.parquet` (all selected features concatenated).
2. **Decision-level fusion (DLF)** — one per-modality model on each `fusion/decision_level_inputs_<W>s/<modality>.parquet`, then a meta-combiner (soft voting: average per-class probabilities; weighted by per-modality val macro-F1). Compared vs a stacking variant (LogisticRegression meta-learner on stacked per-modality proba vectors) — simplest soft-vote is the default; stacking is behind a menu toggle.
3. **Per-modality baselines** — same per-modality models, reported standalone so the researcher can read off each signal's unimodal ceiling.

### Leakage-safe preprocessing

All standardisation is per-fold inside `sklearn.pipeline.Pipeline([StandardScaler(), <estimator>])`. Train/val/test are inherited from M4 SPLIT-* (by-user). No row from a test user ever touches a scaler fitted on train rows.

### Hyperparameter tuning

- `RandomizedSearchCV(n_iter=20, cv=StratifiedKFold(5), scoring="f1_macro", random_state=seed)` on the **train** partition only.
- The full `cv_results_` table is saved per family × strategy × window.
- Best estimator refit on full train, scored on val (model selection) and test (held-out report).

### Class imbalance handling — SMOTE as a first-class module

Imbalance handling ships as its own dedicated helper (`code-helpers-smote`), elevated from a one-line `imblearn` call to a reviewable module so the researcher can audit what synthetic samples get created, per which strategy, and with which class-balance ratio before training sees them.

**Module surface** (lives in `code-helpers-smote`, M8a):

```python
@dataclass
class SmoteConfig:
    strategy: str           # "none" | "smote" | "borderline" | "adasyn" | "random_over"
    sampling_strategy: Union[str, Dict[int, int]]  # "auto" | "not majority" | per-class target counts
    k_neighbors: int = 5    # for SMOTE/borderline/adasyn (ignored for random_over)
    seed: int = 42

def resample_training_set(
    X_train: pd.DataFrame, y_train: np.ndarray, cfg: SmoteConfig,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Returns (X_resampled, y_resampled, stats_dict).

    stats_dict contains: strategy, n_before, n_after, per_class_before,
    per_class_after, synthetic_count, real_count, neighbors_warning (if a
    class has fewer members than k_neighbors).

    Leakage safety: caller must pass the TRAIN fold only. An inline
    assertion checks that `X_train` index doesn't overlap the val/test
    indices tracked in module globals. Emits a UserWarning listing
    synthetic_count at the end of every non-trivial resample.
    """
```

**Variants shipped** (all via `imbalanced-learn`):

| Strategy | Class | When it helps | Caveat |
|---|---|---|---|
| `none` (default) | — | Baseline; pair with `class_weight="balanced"` | Minority classes may underperform |
| `smote` | `SMOTE` | Smooth, linear-interpolation synthetic samples | Can blur decision boundaries in dense minority regions |
| `borderline` | `BorderlineSMOTE` | Only synthesises near decision boundary | Skips easy minority samples; better for SVM / LR |
| `adasyn` | `ADASYN` | Density-adaptive; more samples where classifier struggles | Noisier; can amplify labelling errors |
| `random_over` | `RandomOverSampler` | Cheap naïve duplication | No synthetic diversity |

**Leakage safety:** the resampler is applied **inside the CV fold** by wrapping it in `imblearn.pipeline.Pipeline([StandardScaler, Resampler, Estimator])`. The val/test folds never see synthetic samples. The helper's inline self-test asserts that running `resample_training_set` on val or test indices raises `LeakageError`.

**Per-fold stats logged:** before/after class counts written into `qc.json` under `smote.<fold_id>` so the researcher can audit balance shifts. Every fold prints a one-line summary when enabled.

**Default posture:**

- Tree / linear models: `class_weight="balanced"` baseline; SMOTE **off** by default.
- XGBoost: `sample_weight = compute_sample_weight("balanced", y_train)` at fit time (XGBoost ignores `class_weight`); SMOTE off by default.
- Unsupervised (KMeans / GMM / IF-OvR): SMOTE disabled (resampling synthetic unlabelled rows before clustering introduces non-physiological noise into the feature manifold).
- Menu toggle: researcher picks strategy in the advanced panel; emits a loud UserWarning and records the choice in the manifest so downstream reviewers know synthetic samples were trained against.

Inline self-tests in `code-helpers-smote`: (a) synthetic 3-class imbalanced fixture → SMOTE rebalances to equal counts; (b) small minority class < k_neighbors → warning emitted, auto-adjusts k; (c) leakage guard: calling with a val-index row raises `LeakageError`; (d) deterministic: same seed → identical synthetic samples.

### Metrics + viz

- Per-class precision / recall / F1, macro-F1, balanced accuracy, accuracy, top-2 accuracy.
- Multi-class AUC-ROC (one-vs-rest, macro-averaged), AUC-PR.
- Confusion matrix per family × strategy.
- Cohen's κ for rater-agreement analogy.
- **Metrics dashboard** (`comparison_report.html`): interactive plotly small-multiples of macro-F1 per family × strategy × window, horizontal bar of best-per-family, confusion-matrix heatmaps, per-class F1 faceted by family, hyperparameter-search-result scatter (mean val score vs #params).
- **Per-demographic slices** (age bracket, verbal status, autism severity) — reported but not optimised against; sets up M9 fairness audit.

### Edge deployment export

- `skl2onnx.convert_sklearn(pipeline, initial_types=[('input', FloatTensorType([None, n_features]))])` for each best-per-family model.
- **SVM with RBF kernel** is a known ONNX slow path — we export anyway and flag latency > 100 ms in the report.
- `onnxruntime.InferenceSession` numerical-equivalence check: abs diff vs native sklearn output < 1e-4 on a 100-row val sample.
- Per-model report: file size (bytes), CPU inference latency per window (mean + p95 over 1000 runs on researcher's laptop).
- Optional int8 quantization via `onnxruntime.quantization.quantize_dynamic` — off by default, menu toggle.

### Output layout

```text
data/runs/<run_id>/models/M8A-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                   # source_tag="m8a_v1", source_run, source_fe_ids (per-user),
                                  #   partition_source ("m4"|"m8a_internal"), families[], strategies[],
                                  #   windows[15, 30], seed, packages, n_train/val/test rows per window,
                                  #   elapsed_s, edge_export_format ("onnx"), quantization (bool),
                                  #   smote: {strategy, sampling_strategy, k_neighbors,
                                  #           per_fold_stats: [...]}
  classifiers/
    feature_level/<family>/<W>s/
      model.joblib                # sklearn Pipeline (scaler + estimator)
      metrics.json                # dual-key machine/display for every metric
      confusion_matrix.csv
      feature_importance.csv      # tree families only (skips SVM/LR abs-coef separately)
      hpo_results.csv             # full RandomizedSearchCV cv_results_
    decision_level/<family>/<W>s/
      per_modality/<mod>.joblib   # 6 modality models
      combiner.joblib             # soft-vote combiner (or stacking LR if toggle)
      metrics.json
      hpo_results.csv             # per-modality (concatenated)
    per_modality_baseline/<family>/<W>s/<mod>.joblib + metrics.json
  edge_exports/
    <family>_<strategy>_<W>s.onnx
    size_latency.csv              # rows: family/strategy/window/size_kb/latency_ms_mean/p95
    equivalence.json              # max abs diff ONNX vs native per model
  comparison_report.html          # primary deliverable
  figures/
    dashboard_<W>s.html           # small-multiples per family × strategy
    confusion_<family>_<strategy>_<W>s.html
    per_class_f1_<W>s.html
    hpo_scatter_<family>_<strategy>_<W>s.html
    size_latency_<W>s.html
  qc.json                         # train/val/test class balance, per-family convergence warnings,
                                  #   SMOTE toggle state, per-modality n_features counts
```

### Notebook cell plan (~26 cells)

| #  | id                                 | type | purpose |
|----|------------------------------------|------|---------|
| 1  | `md-intro`                         | md   | What M8a produces; classification vs sequence split; edge constraint; research arm (FLF vs DLF) |
| 2  | `code-setup`                       | code | Imports (sklearn, xgboost, imblearn, skl2onnx, onnxruntime, plotly, jinja2); constants `RUNS_ROOT`, `EMOTION_LABELS`, `SIGNAL_TO_MODALITY`, `M8A_SOURCE_TAG = "m8a_v1"` |
| 3  | `md-design`                        | md   | Model menu table, three-strategy design, leakage-safe pipeline, HPO strategy, edge export |
| 4  | `code-helpers-io`                  | code | `_atomic_write_text`, `_atomic_write_df`, `_atomic_write_json` (copied verbatim from M7), `_auto_m8a_id`, `_packages_snapshot` extended with sklearn/xgboost/torch/onnx versions |
| 5  | `code-helpers-data`                | code | `load_feature_level(run, fe_ids, window_s) -> (X_df, y, partition, uid)`; `load_decision_level(...) -> dict[modality, (X_df, y, partition, uid)]`; inline self-test on a tiny fixture dict |
| 6  | `code-helpers-smote`               | code | `SmoteConfig` dataclass + `resample_training_set(...)` + `LeakageError`; imports SMOTE / BorderlineSMOTE / ADASYN / RandomOverSampler from `imblearn`; per-strategy inline self-tests (balance, small-minority warning, leakage guard, determinism) |
| 7  | `code-helpers-pipeline`            | code | `build_pipeline(family, params, smote_cfg) -> imblearn.Pipeline` (StandardScaler + optional Resampler + estimator) so SMOTE applies inside every CV fold; family registry dict |
| 8  | `code-helpers-hpo`                 | code | `tune(family, X_tr, y_tr, seed) -> (best_est, cv_results_df)` via RandomizedSearchCV; inline self-test on a 50-row synthetic 3-class dataset |
| 9  | `code-helpers-fusion`              | code | `train_decision_fusion(per_mod_models, val_X_by_mod, val_y, combiner) -> combiner_model`; supports `"soft_vote"` (default) and `"stacking_lr"` |
| 9b | `code-helpers-unsupervised`        | code | `ClusterThenLabel` wrapper for KMeans/GMM (soft cluster membership × majority-label matrix → `.predict_proba`); `OneVsRestIsolationForest` (13 per-class IF models, softmax over decision_function at inference); inline self-tests for each |
| 10 | `code-helpers-metrics`             | code | `score_multiclass(y_true, y_pred, y_proba, labels) -> dict[machine/display]` — per-class + macro metrics, confusion matrix DF |
| 11 | `code-helpers-export`              | code | `export_onnx(pipeline, n_features, path)`, `latency_bench(onnx_path, n=1000) -> dict`, `equivalence_check(pipeline, onnx_path, X_sample, tol=1e-4)` |
| 12 | `code-helpers-viz`                 | code | `fig_dashboard(metrics_df)`, `fig_confusion(cm, labels)`, `fig_per_class_f1(metrics_df)`, `fig_hpo_scatter(cv_results_df)`, `fig_size_latency(edge_df)`; reuses `fig_to_div` / `fig_save_standalone` |
| 13 | `code-helpers-report`              | code | jinja2 template for `comparison_report.html` |
| 14 | `md-menu`                          | md   | Pick a run, windows, families, strategies, toggles |
| 15 | `code-menu`                        | code | ipywidgets: run dropdown, window multi-select (15, 30), family multi-select (DT/RF/SVM/LR/XGB/KMeans/GMM/IF-OvR), strategy multi-select (FLF, DLF, per_modality), DLF combiner radio (soft_vote, stacking_lr), **SMOTE accordion** (strategy radio: none/smote/borderline/adasyn/random_over + `sampling_strategy` dropdown + `k_neighbors` int), quantize toggle, advanced (`n_iter_hpo`, `cv_folds`, `seed`) |
| 16 | `code-menu-fallback`               | code | Headless fallback: latest run with `features/FE-*/` in ≥ 1 user; sets `M8A_SKIPPED = True` otherwise (sentinel from M4–M7) |
| 17 | `code-load`                        | code | Resolve menu → FE-id per user (latest), load fusion parquets + decision-level inputs; inherit M4 SPLIT-* partition (same code path as M7) |
| 18 | `code-eligibility`                 | code | Filter to users with both 15 s + 30 s feature tables non-empty; HTML status table |
| 19 | `code-train-flf`                   | code | Feature-level fusion loop: for family × window → `tune` → fit on full train → score val + test → persist model + metrics + hpo_results |
| 20 | `code-train-dlf`                   | code | Decision-level fusion loop: for family × window × modality → tune+fit per-modality; combine via `train_decision_fusion`; persist modality models + combiner + metrics |
| 21 | `code-train-per-modality`          | code | Unimodal baselines: per-modality per-family, persist alongside DLF |
| 22 | `code-edge-export`                 | code | For each best-per-family model: export ONNX, run equivalence check, bench latency; persist `edge_exports/` + `size_latency.csv` |
| 23 | `code-assemble-report`             | code | Build `comparison_report.html` + dashboard figures from all metrics dicts |
| 24 | `code-finalise`                    | code | `run_m8a(run_folder, cfg) -> manifest` pure function wires everything above; atomic-writes manifest.json + qc.json; "Run M8a" button call |
| 25 | `code-verify`                      | code | Re-read `manifest.json`; assert `source_tag == "m8a_v1"`, every requested family × strategy × window has a model file + metrics.json, every ONNX file non-empty, `equivalence.json` max diff < 1e-4, `comparison_report.html` > 50 KB |
| 26 | (optional) `code-demo`             | code | Load one model, predict on a val sample, render confusion heatmap inline |

---

## M8b — Sequence Prediction (`08_M8b_sequence.ipynb`)

### Design — architecture menu

Two PyTorch architectures, compared head-to-head:

| Arch    | Class                                    | Rationale |
|---------|------------------------------------------|-----------|
| BiLSTM  | `nn.LSTM(..., bidirectional=True)`       | Baseline sequence learner; captures dependencies in both directions within the 3-min lookback |
| GRU     | `nn.GRU(..., bidirectional=True)`        | Fewer parameters than LSTM (~25 % smaller); often matches or beats LSTM on short sequences; preferred candidate for edge |

Both share the same head: `Dropout → Linear(hidden × 2, 64) → ReLU → Linear(64, 13)` producing 13 logits. Loss: `BCEWithLogitsLoss(pos_weight=per_class_weight)` for multi-label Bernoulli output.

### Rules-of-thumb sizing (user request: "decide on best hidden layers / neurons per layer using rules of thumb")

Input per timestep `F ≈ 40–60` (n_selected_features from M7's selected_features_<W>s.json, typically 47 for 15 s windows). Output `O = 13`. Lookback `T = 12` (15 s) or `T = 6` (30 s). Anchor rules:

- **Heaton (2008):** hidden ≈ mean(I, O) = (50 + 13) / 2 ≈ 32 → round up to 64 (power-of-two, GPU/mobile-efficient).
- **Stanford "2/3 in + out":** hidden ≈ 2/3 × (I + O) ≈ 42 → round up to 64.
- **Upper bound (Hagan et al.):** hidden ≤ 2 × I = ~100 → 128 is the ceiling we'll try.
- **Layer count:** single RNN layer first (shallow nets generalise better on small datasets); add a second only if val AUC-PR plateaus AND train AUC-PR still improving. 3+ layers overfit on datasets this size.

**Default config:** 1 × Bi{LSTM|GRU}(hidden=64) → dropout(0.3) → Linear(128 → 64) → ReLU → Linear(64, 13). Hyperparameter grid explores {hidden ∈ [32, 64, 128], n_layers ∈ [1, 2], dropout ∈ [0.2, 0.3], lr ∈ [1e-3, 5e-4]} — 3 × 2 × 2 × 2 = 24 configs, trained one by one (not RandomizedSearchCV; manual grid loop so we can atomic-write each trial's curves).

### Edge params budget check

- BiLSTM(F=50, H=64, layers=1, bi): 4 × (H × (2F + 2H + 1)) ≈ 58 500 params per direction × 2 ≈ 58 K
- Dense head: 128 × 64 + 64 × 13 = 9 024 params
- **Total ≈ 68 K params ≈ 272 KB FP32 ≈ 68 KB INT8** — well under 10 MB budget.
- GRU variant ≈ 75 % the size (~51 K params → 204 KB FP32).

If HPO picks `hidden=128, layers=2` (overfit risk on small datasets), total climbs to ~525 K params ≈ 2 MB FP32 / 500 KB INT8 — still comfortable.

### Training loop

- Optimiser: `AdamW(lr=1e-3, weight_decay=1e-4)`
- LR schedule: `CosineAnnealingLR(T_max=epochs)`
- Epochs: 30 with `EarlyStopping(patience=5, monitor="val_macro_auc_pr")`
- Batch size: 64 (CPU-friendly; bump to 128 if train > 10 K sequences)
- Gradient clipping: `clip_grad_norm_(1.0)` for RNN stability
- `pos_weight` in BCE: `(n_neg / n_pos)` per-class on train (prevents majority class ("Happy") from dominating gradient)
- Reproducibility: seed numpy + torch + random; `torch.use_deterministic_algorithms(True)` where supported

### Metrics + viz

- Per-emotion AUC-ROC + AUC-PR, macro + micro averages
- Hamming loss (mean fraction of incorrectly predicted labels)
- Precision @ threshold = 0.5, best-F1 threshold per class
- Coverage (mean #labels predicted per sample) vs ground truth coverage
- Calibration: reliability diagram per emotion (optional if time)
- Training curves: train+val loss, train+val macro-AUC-PR per epoch (interactive plotly per run)
- Confusion-style heatmap (multi-label: co-occurrence of true-positive and false-positive labels)

### Edge deployment export

- `torch.onnx.export(model, dummy_input, path, opset_version=17, input_names=["X"], output_names=["logits"], dynamic_axes={"X": {0: "batch"}})`
- ONNX Runtime numerical equivalence check (abs diff < 1e-4) on 100 val sequences
- Optional: `torch.jit.trace` for PyTorch Mobile (off by default; menu toggle — documents that ONNX is the primary path and TorchScript is for a hypothetical native PyTorch mobile deploy)
- Latency bench: mean + p95 over 1000 inference runs on researcher's laptop CPU
- Size report: FP32 .pt, exported ONNX, INT8-quantized ONNX (via `quantize_dynamic`)

### Output layout

```text
data/runs/<run_id>/models/M8B-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                   # source_tag="m8b_v1", source_run, source_fe_ids, architectures[],
                                  #   windows[15, 30], seed, packages (incl torch), best_hparams_per_arch,
                                  #   edge_export_format, quantization (bool), elapsed_s
  sequence_models/<arch>/<W>s/
    best.pt                       # state_dict + hparams
    training_curves.csv           # epoch, train_loss, val_loss, train_auc_pr, val_auc_pr
    metrics.json                  # dual-key; per-emotion + macro AUC-ROC/PR, Hamming, coverage
    hpo_runs.csv                  # one row per grid config: hparams + val_auc_pr final + convergence_epoch
    training_curves.html          # interactive plotly
  edge_exports/
    <arch>_<W>s.onnx
    <arch>_<W>s_int8.onnx         # optional, if quantize toggle on
    size_latency.csv
    equivalence.json
  comparison_report.html
  figures/
    auc_pr_per_emotion_<arch>_<W>s.html
    training_curves_<arch>_<W>s.html
    arch_comparison.html          # BiLSTM vs GRU side-by-side
    size_latency.html
  qc.json                         # class prevalence per-emotion, n_sequences per partition,
                                  #   n_sequences dropped (fully-NaN window), per-arch convergence flag
```

### Notebook cell plan (~24 cells)

| #  | id                            | type | purpose |
|----|-------------------------------|------|---------|
| 1  | `md-intro`                    | md   | Problem framing; 3-min lookback → 1-min horizon; edge constraint; BiLSTM vs GRU research comparison |
| 2  | `code-setup`                  | code | Imports (torch, onnx, onnxruntime, plotly); constants; reproducibility setup |
| 3  | `md-design`                   | md   | Architecture menu table; rules-of-thumb sizing derivation; param budget check |
| 4  | `code-helpers-io`             | code | Atomic writes; `_auto_m8b_id`; `_packages_snapshot` extended for torch/onnx |
| 5  | `code-helpers-data`           | code | `load_sequences(run, fe_ids, window_s) -> dict[partition, (X, y_now, y_next1min, uid, t_anchor)]`; standardise X per-feature using train-fold μ/σ (persisted for ONNX export); handle NaN inputs via `fillna(0.0)` with a recorded count |
| 6  | `code-helpers-models`         | code | `BiLSTMClassifier(nn.Module)`, `GRUClassifier(nn.Module)` with configurable hidden/layers/dropout; param-count helpers; sanity test forward pass on random input |
| 7  | `code-helpers-train`          | code | `train_one(model, train_loader, val_loader, cfg) -> (best_state, curves_df, metrics_dict)`; early-stop monitor, grad clip, cosine LR, pos_weight BCE |
| 8  | `code-helpers-metrics`        | code | `score_multilabel(y_true, y_proba, labels) -> dict[machine/display]` — per-emotion + macro AUC-ROC/PR, Hamming, coverage |
| 9  | `code-helpers-export`         | code | `export_onnx_torch(model, n_features, lookback, path)`, `quantize_int8(onnx_path, out_path)`, `bench_latency(onnx_path, n=1000)`, `equiv_check(model, onnx_path, X_sample)` |
| 10 | `code-helpers-viz`            | code | `fig_training_curves(curves_df)`, `fig_auc_pr_per_emotion(metrics)`, `fig_arch_comparison(arch_metrics)`, `fig_size_latency(edge_df)` |
| 11 | `code-helpers-report`         | code | jinja2 template for `comparison_report.html` |
| 12 | `md-menu`                     | md   | Pick a run, windows, architectures, hparam grid, toggles |
| 13 | `code-menu`                   | code | ipywidgets: run dropdown, window multi-select, arch multi-select (BiLSTM, GRU), hparam grid accordion (hidden sizes, layers, dropout, lr), epochs, batch, early-stop patience, quantize toggle, seed |
| 14 | `code-menu-fallback`          | code | Headless fallback: latest run with `sequences_<W>s.npz` in ≥ 1 user; sets `M8B_SKIPPED = True` otherwise |
| 15 | `code-load`                   | code | Load per-user NPZ, concatenate across users per partition, fit train-fold standardiser, persist scaler params |
| 16 | `code-eligibility`            | code | Filter to users with both 15 s + 30 s sequences non-empty + ≥ 50 sequences per partition; HTML status table |
| 17 | `code-train-loop`             | code | Nested loop: arch × window × hparam-grid. Per config, call `train_one`, record final val macro-AUC-PR + epochs-to-best; persist best-per-(arch, window) model.pt + training_curves.csv + hpo_runs.csv |
| 18 | `code-test-eval`              | code | For each best-per-(arch, window) model: score test; persist metrics.json; generate per-emotion AUC-PR + training curve figures |
| 19 | `code-edge-export`            | code | For each best-per-(arch, window): ONNX export + equivalence + latency; optional INT8 quantization; persist `edge_exports/` + `size_latency.csv` |
| 20 | `code-assemble-report`        | code | Build `comparison_report.html` (arch comparison, per-emotion breakdown, training curves, edge trade-off) |
| 21 | `code-finalise`               | code | `run_m8b(run_folder, cfg) -> manifest` pure function; atomic-writes manifest.json + qc.json |
| 22 | `code-verify`                 | code | Re-read manifest, assert `source_tag == "m8b_v1"`, best.pt non-empty per (arch, window), ONNX non-empty, equivalence < 1e-4, report > 50 KB, metrics.json has all 13 emotion keys |
| 23 | (optional) `code-demo`        | code | Load best GRU, run inference on 1 val sequence, render next-minute-probabilities bar chart inline |
| 24 | `md-outro`                    | md   | Hand-off to M9 (evaluation + fairness) and M10 (live replay) |

---

## Reuse from earlier notebooks

| Helper                                    | Source                  | Use in M8a / M8b |
|-------------------------------------------|-------------------------|-------------------|
| `_atomic_write_text/df/json`              | M7 `code-finalise`      | every M8 write |
| `_auto_<prefix>_id`                       | M4–M7                   | M8A-id / M8B-id |
| Sentinel-guarded headless fallback        | M4–M7 `code-menu-fallback` | `M8A_SKIPPED` / `M8B_SKIPPED` |
| `_packages_snapshot()`                    | M6/M7                   | extended with sklearn / xgboost / torch / onnx versions |
| `fig_to_div` / `fig_save_standalone`      | M5                      | every M8 figure |
| `EMOTION_LABELS`                          | M7                      | class axis |
| `SIGNAL_TO_MODALITY`                      | M7                      | modality grouping for DLF |
| M4 SPLIT-* partition inheritance          | `_build_m7_notebook.py` lines 1639–1658 | M8 never re-splits; honours the same by-user partition |
| Dual-key `{machine, display}` JSON        | M5 onwards              | all metrics.json files |
| jinja2 report template pattern            | M5/M6/M7                | `comparison_report.html` both notebooks |

**TODO (separate PR, not this one):** lift `_atomic_write_*`, `_auto_id`, `_packages_snapshot`, plotly helpers, `EMOTION_LABELS`, `SIGNAL_TO_MODALITY` into `backend/core/` now that M5–M8 all depend on them. Defer until M8 is field-tested, following V3 principle #8 ("notebook-first, package later").

## New dependencies (added to `backend/pyproject.toml`)

- `xgboost>=2.0` — XGBClassifier for M8a
- `imbalanced-learn>=0.12` — SMOTE + imblearn.Pipeline in M8a (toggle-gated)
- `torch>=2.2` (CPU wheel) — M8b only
- `onnx>=1.15` — shared export format
- `skl2onnx>=1.16` — sklearn → ONNX conversion for M8a
- `onnxruntime>=1.17` — equivalence + latency bench for both notebooks
- `onnxmltools>=1.12` — XGBoost → ONNX fallback when skl2onnx doesn't cover it

CPU-only torch wheel keeps the dep small (~200 MB); researcher's laptop is the training target, not CUDA. Record in `code-setup` a CPU-only notice so users don't wait for CUDA probing.

## Verification

1. **Build notebooks** via one-shot `_build_m8a_notebook.py` + `_build_m8b_notebook.py` (same nbformat pattern as M3–M7). Each writes its peer `08_M8a_classification.ipynb` / `08_M8b_sequence.ipynb` in `backend/notebooks/`.

2. **Headless 9-notebook check** — extend the existing 7-notebook check loop to `['notebooks/01…', …, 'notebooks/07_M7_features.ipynb', 'notebooks/08_M8a_classification.ipynb', 'notebooks/08_M8b_sequence.ipynb']`. Expect: 0 errors; UserWarning / FutureWarning / DeprecationWarning / RuntimeWarning stderr tolerated. Bump `timeout=1200` → `timeout=1800` to accommodate M8b's longer DL training (the e2e test will use a small epochs override so this only matters if the notebook runs end-to-end in CI).

3. **End-to-end tests** (`_test_m8a_classification.py`, `_test_m8b_sequence.py`) — same pattern as M5–M7:
   - Clone `RUN-20260421-091948-0001` → `RUN-20260421-TEST-M8*`
   - Programmatically run M6 → M7 first (nbclient code-test-override chain) so the fixture has features + sequences
   - Inject code-test-override after M8's `code-menu`:
     - M8a: `M8A_RUN_ID=<fixture>`, `M8A_WINDOWS=[15]` (one window only to speed up test), `M8A_FAMILIES=["RF", "LR", "KMeans"]` (two supervised + one unsupervised to exercise both wrappers), `M8A_STRATEGIES=["feature_level", "decision_level"]`, `M8A_SMOTE={"strategy": "smote", "sampling_strategy": "not majority", "k_neighbors": 3}` (exercises the SMOTE module + leakage guard + per-fold stats), `M8A_N_ITER_HPO=3` (was 20), `M8A_CV_FOLDS=2`, `M8A_SEED=42`
     - M8b: `M8B_RUN_ID=<fixture>`, `M8B_WINDOWS=[15]`, `M8B_ARCHS=["GRU"]` (one arch to speed up), `M8B_HPARAM_GRID={"hidden":[32], "n_layers":[1], "dropout":[0.2], "lr":[1e-3]}` (1 config), `M8B_EPOCHS=3` (was 30), `M8B_BATCH=32`, `M8B_SEED=42`
   - Execute headless
   - Disk re-checks:
     - **M8a:** `models/M8A-*/manifest.json` has `source_tag == "m8a_v1"` and `smote.strategy == "smote"` with non-empty `per_fold_stats`; every (family × strategy × window) combination has `model.joblib` + `metrics.json` + `hpo_results.csv`; every `edge_exports/*.onnx` non-empty; `equivalence.json` max diff < 1e-3 (looser for small fixtures); `comparison_report.html > 50 KB`; `metrics.json` has all 13 emotion keys per confusion row + macro metrics; the KMeans unsupervised model's `metrics.json` contains a `cluster_to_label_map` field
     - **M8b:** `models/M8B-*/manifest.json` has `source_tag == "m8b_v1"`; `sequence_models/<arch>/<W>s/best.pt` non-empty; `training_curves.csv` has ≥ 3 rows (epochs); `edge_exports/<arch>_<W>s.onnx` non-empty; ONNX inference on 5 val sequences equivalent to PyTorch within 1e-3; `metrics.json` has per-emotion AUC-PR; report > 50 KB
   - Cleanup fixture in `finally:` block

4. **Interactive smoke test** — open each notebook in VS Code, run on `RUN-20260421-091948-0001`, confirm:
   - Run button builds all selected models; dashboard renders in-cell plotly dashboard
   - `comparison_report.html` opens in browser with dashboard + confusion matrices + edge size/latency table
   - For M8b: training curves animate per-epoch; GRU vs BiLSTM side-by-side bar chart renders

5. **Update `ERROR_LOG.md`** — add M8a + M8b row in summary, per-cell status tables, reproduction snippets (now 9 notebooks).

6. **Update `CLAUDE.md`** — flip M8 row from "Planned" to "Delivered — `08_M8a_classification.ipynb` + `08_M8b_sequence.ipynb`" (or whatever the user settles). Update "Planned Modules" header to "(M9 – M11)". Add Repository Structure entries for `models/M8A-*/` and `models/M8B-*/`. Bump headless-check snippet. Document new dependencies.

## Out of scope for M8 (intentional)

- **Fairness audit per demographic subgroup.** M9 — M8 reports demographic-sliced metrics but does not optimise against them.
- **Live packet replay / windowed inference loop.** M10 — M8 produces the ONNX models M10 will consume; it does not wire a replay harness.
- **Continual learning / drift detection / model rollback.** M11.
- **Cloud deployment / model registry.** Out of scope; manifest + joblib/ONNX on disk is the registry for V3.
- **SHAP / explainability beyond feature_importance.** Deferred to a research-arm follow-up.
- **Android / iOS device latency benchmarking.** M8 measures on researcher's laptop CPU; on-device benchmarks land in M10 where we'll have a real mobile harness.
- **Bayesian HPO (Optuna).** Stick with RandomizedSearchCV (deterministic + reproducible). Optuna is a follow-up if randomized search hits a ceiling.
- **Multi-GPU / distributed training.** CPU-only target; no need.
- **Pre-trained foundation models / self-supervised pre-training.** V4+.

## Why this design over alternatives considered

- **Single combined M8 notebook** — rejected; ~50 cells, mixed stacks (sklearn + torch), long test runtime. Splitting on family (classification vs sequence) is the clean seam.
- **Train inside M7** — rejected; violates the V3 principle "separate what you know from what you infer". M7 features are derivable from signals; M8 predictions depend on training data and hyperparameters. They must live in different modules with different `source_tag`.
- **TFLite as primary edge format** — rejected; requires TF conversion (PyTorch → ONNX → TF → TFLite), adds 2 brittle hops. ONNX Runtime Mobile covers Android + iOS + web with one artifact. Can revisit if mobile vendor requires TFLite specifically.
- **Keras / TensorFlow for the sequence head** — rejected; adds a second DL stack. PyTorch alone keeps the dep surface minimal and matches where the research community has settled for physiological sequence modelling.
- **Skip KMeans / GMM "cluster-then-label"** — rejected; user explicitly asked for unsupervised methods. The cluster-then-label baseline is the standard academic comparison (shows how much labels actually help beyond structure-in-the-features alone).
- **Stacking as default DLF combiner** — rejected; soft-voting is simpler, interpretable, and the literature shows it competitive with stacking on small datasets. Stacking is a menu toggle for researchers who want it.

## Critical files to create / modify

**Create:**
- `backend/notebooks/_build_m8a_notebook.py` (~2500 lines, mirrors `_build_m7_notebook.py` pattern)
- `backend/notebooks/_build_m8b_notebook.py` (~2200 lines)
- `backend/notebooks/08_M8a_classification.ipynb` (regenerated from builder; never hand-edited)
- `backend/notebooks/08_M8b_sequence.ipynb` (regenerated from builder)
- `backend/notebooks/_test_m8a_classification.py` (~500 lines)
- `backend/notebooks/_test_m8b_sequence.py` (~500 lines)

**Modify:**
- `backend/pyproject.toml` — add xgboost, imbalanced-learn, torch, onnx, skl2onnx, onnxruntime, onnxmltools
- `backend/notebooks/ERROR_LOG.md` — add M8a + M8b rows (headless-check status + per-cell tables + reproduction snippet; bump 7→9 notebook loop + timeout 1200→1800)
- `CLAUDE.md` — flip M8 status row; Repository Structure tree gains `models/M8A-*/` and `models/M8B-*/` subtrees; Layer 3 headless-check snippet updated; Planned-Modules header → "(M9 – M11)"
