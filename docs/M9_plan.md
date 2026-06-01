# Plan — M9 End-to-End Pipeline Test, Model Evaluation & HPO Recommendation

## Context

M8a (`08_M8a_classification.ipynb`) and M8b (`08_M8b_sequence.ipynb`) are now delivered: trained sklearn classifiers (DT, RF, SVM, LogReg, XGB, KMeans, GMM, IsolationForest-OvR) and PyTorch sequence models (BiLSTM, GRU) live on disk under `data/runs/<run>/models/M8A-*/` and `M8B-*/`. Each saved model carries its train-fit standardiser inside the pipeline (sklearn `StandardScaler` as the first step of every joblib; PyTorch `scaler_mean/std` arrays inside `best.pt`). Test scoring already happens during training — but with two limitations:

1. The "test" metrics live inside per-model `metrics.json` files scattered across `classifiers/.../<W>s/` and `sequence_models/<arch>/<W>s/`. There is no single side-by-side ranking of every model on the held-out partition, no FLF-vs-DLF comparison, and no fairness audit.
2. The pipeline has never been replayed end-to-end on test data only — so contract bugs that would only surface on a held-out user (missing demographic, NaN preprocessing edge case, schema drift between `features_<W>s.parquet` and the model's expected input) have no regression test.

**M9 closes both gaps.** It is a *post-training* evaluation notebook that:
- Replays M6 → M7 deterministically on the test partition's raw signals using train-fit selectors / pinned `selected_features_<W>s.json` (no fitting, no leakage). This validates "data flow is smooth and seamless" through every module except M5 (EDA is design-time only).
- Runs every saved M8a / M8b model on the resulting test features (the saved `StandardScaler` inside each pipeline transforms — never re-fits).
- Produces a single `evaluation_report.html` with: per-model test metrics, family × strategy × window comparison tables, FLF-vs-DLF head-to-head, demographic fairness slicing, and a per-model HPO-recommendation recipe inferred from the train/val/test metric gap.

The user emphasised: "consider that there are enough data to do all the testing." — so M9 may assume non-thin test partitions for default thresholds, with an explicit `M9_THIN_FIXTURE_OK` toggle for the 2-user CI fixture.

## Decisions baked in (no further user clarification needed)

1. **One notebook, not split.** All evaluation / fairness / HPO recommendation in `09_M9_evaluation.ipynb`. Stack is sklearn + torch (read-only inference) + scipy.stats — no new dependency families.
2. **Pipeline replay on test users is the default**, behind a toggle. The cheap path (read existing `features_<W>s.parquet` and filter `partition == "test"`) is the fallback when the toggle is off.
3. **Demographics slicing is mandatory.** Fields: `age` (3 brackets: 5–8, 9–11, 12–15), `gender`, `ethnicity`, `severity`, `communication`, `comorbidity`. Per-slice macro-F1 / macro-AUC-PR plus chi² independence on confusion-matrix counts and KS two-sample on per-emotion test scores across slices.
4. **HPO recommendations are rule-based, not auto-tuned.** M9 reads the train/val/test gap from each model's metrics.json and emits a per-family recipe (e.g. RF train>>test → suggest `max_depth ∈ [5, 10]` + `min_samples_leaf ∈ [5, 10]`). No retraining inside M9.
5. **Dual-key `{machine, display}` JSON** propagates to every numeric metric M9 emits.
6. **Atomic writes, auto-numbered IDs, sentinel-guarded headless fallback** — same skeleton as every other module.

## Inputs (what's on disk after M8)

- `data/runs/<run>/splits/SPLIT-*/manifest.json` — `global.users.test` is the authoritative held-out user list.
- `data/runs/<run>/user_<uid>/combined.csv` (raw 64 Hz multimodal) — input to the optional M6→M7 replay path.
- `data/runs/<run>/user_<uid>/features/FE-*/features_<W>s.parquet`, `fusion/feature_level_<W>s.parquet`, `fusion/decision_level_inputs_<W>s/<mod>.parquet`, `sequence_3min/sequences_<W>s.npz`, `selection/selected_features_<W>s.json` — pre-computed test features (cheap path) + the pinned selector state (replay path).
- `data/runs/<run>/participants.csv` — schema `user_id, age, gender, ethnicity, severity, communication, severity_multiplier`. Joined to test rows on `uid`.
- `data/runs/<run>/models/M8A-<id>/manifest.json` + `classifiers/{feature_level,decision_level,per_modality_baseline}/<family>/<W>s/{model.joblib, metrics.json, hpo_results.csv}` + DLF `combiner.joblib` + `qc.json`.
- `data/runs/<run>/models/M8B-<id>/manifest.json` + `sequence_models/<arch>/<W>s/{best.pt, training_curves.csv, metrics.json, hpo_runs.csv}`.

## Outputs

```
data/runs/<run>/eval/M9-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                      # source_tag="m9_v1", source_run, m8a_id, m8b_id,
                                     #   pipeline_replay (bool), n_test_users, n_test_rows,
                                     #   n_test_sequences, packages, seed, elapsed_s
  evaluation_report.html             # primary deliverable
  m8a_test_metrics/
    <family>_<strategy>_<W>s.json    # dual-key per-class precision/recall/F1, macro-F1,
                                     #   accuracy, balanced_acc, macro AUC-ROC, AUC-PR, κ,
                                     #   confusion_matrix (DataFrame as records)
  m8b_test_metrics/
    <arch>_<W>s.json                 # dual-key per-emotion AUC-ROC/PR, Hamming, coverage,
                                     #   best-F1 threshold per class
  comparison/
    ranking_<W>s.csv                 # rows: family, strategy, val_macro_f1, test_macro_f1,
                                     #   train_test_gap, rank
    flf_vs_dlf_<W>s.csv              # one row per family: flf_test, dlf_test, delta
    family_vs_family_<W>s.csv        # macro-F1 wide pivot
    arch_comparison.csv              # M8b: bilstm_test_auc_pr, gru_test_auc_pr per W
  fairness/
    <demographic>__<model_id>.csv    # per-slice n, macro-F1, balanced_acc, p_chi2, ks_p_max
    summary.json                     # disparate-impact flags per (model, demographic)
  hpo_recommendations/
    <model_id>.json                  # {family, gap_diagnosis, recipe: [{param, range, why}]}
    summary.md                       # human-readable narrative grouped by diagnosis class
  figures/
    test_ranking_<W>s.html           # bar chart of test macro-F1 per (family × strategy)
    flf_vs_dlf_<W>s.html
    train_val_test_gap_<W>s.html     # scatter: x=train_score, y=test_score, hue=family
    fairness_heatmap_<demographic>.html
    arch_per_emotion_<W>s.html       # M8b per-emotion AUC-PR by arch
    confusion_<best_per_W>s.html
  qc.json                            # n_test_users, n_test_rows per W, n_test_sequences per W,
                                     #   demographic_balance per slice, eligibility flags
```

## Notebook cell plan (~25 cells)

| #   | id                              | type | purpose |
|-----|---------------------------------|------|---------|
|  1  | `md-intro`                      | md   | What M9 produces / consumes; pipeline-replay design; HPO-recommendation engine |
|  2  | `code-setup`                    | code | Imports (sklearn, torch, scipy.stats, plotly, jinja2); `RUNS_ROOT`, `EMOTION_LABELS`, `M9_SOURCE_TAG = "m9_v1"`, `AGE_BRACKETS = [(5,8),(9,11),(12,15)]` |
|  3  | `md-design`                     | md   | The 6 sections + output layout + contracts |
|  4  | `code-helpers-io`               | code | `_atomic_write_text/df/json/bytes`, `_auto_m9_id`, `_packages_snapshot()` |
|  5  | `code-helpers-load-models`      | code | `load_m8a(run, m8a_id) -> {family, strategy, w → joblib pipeline}`; `load_m8b(run, m8b_id) -> {arch, w → (model, scaler_mean, scaler_std, hparams)}`. M8b uses `BiLSTMClassifier`/`GRUClassifier` re-instantiated from saved hparams; state_dict loaded; eval mode. **No re-fitting anywhere.** |
|  6  | `code-helpers-pipeline-replay`  | code | `replay_m6_m7_on_users(run, uids, fe_ids_by_user) -> dict[uid, dict[w → DataFrame]]`. Reads each user's raw `combined.csv`, applies M6 transforms (filters / motion / hampel — all deterministic), then M7 with `selection/selected_features_<W>s.json` *pinned from disk*. Asserts the resulting columns equal the model's expected feature set. **Scaler is NOT re-fit** — the saved sklearn pipeline applies its train-fit `StandardScaler` at predict time. |
|  7  | `code-helpers-inference`        | code | `infer_flf(pipe, X) -> (y_pred, y_proba)`; `infer_dlf(per_mod_pipes, combiner, X_by_mod) -> (y_pred, y_proba)`; `infer_seq(model, scaler, X) -> y_proba`. Single thread, batch=full test partition. |
|  8  | `code-helpers-metrics`          | code | `score_classification(y_true, y_pred, y_proba, labels) -> dual-key dict`; `score_multilabel(y_true, y_proba, labels) -> dual-key dict`. Identical surface to M5/M8 dual-key contract. |
|  9  | `code-helpers-fairness`         | code | `slice_by_demographic(rows_df, participants_df, field, age_brackets) -> dict[level → indices]`. `chi2_independence(observed_table)` and `ks_score_distribution(scores_by_slice)` — *reuse from M5* (`_build_m5_notebook.py:422`, `:468`); copy-paste the helpers (V3 principle 8 — defer lifting until ≥ 2 modules consume them; M5/M9 will be the second consumer so the lift becomes a clean follow-up PR). |
| 10  | `code-helpers-comparison`       | code | `rank_models(metrics_rows) -> sorted DataFrame`; `flf_vs_dlf_table(metrics_rows)`; `family_vs_family_pivot(metrics_rows)`. |
| 11  | `code-helpers-hpo-recommend`    | code | `recommend(family, strategy, train_score, val_score, test_score, hpo_results) -> {gap_diagnosis, recipe}`. Diagnoses: `overfit` (train − test > 0.15), `underfit` (train < 0.5), `high_variance` (val − test > 0.1), `well_fit`. Per-family recipe registry (see "HPO recipe registry" below). |
| 12  | `code-helpers-viz`              | code | `fig_test_ranking`, `fig_flf_vs_dlf`, `fig_train_val_test_gap`, `fig_fairness_heatmap`, `fig_arch_per_emotion`, `fig_confusion`. Reuses `fig_to_div`/`fig_save_standalone`. |
| 13  | `code-helpers-report`           | code | jinja2 template `render_m9_report(...)` — sections in the order: (1) summary, (2) M8a evaluation, (3) M8b evaluation, (4) FLF vs DLF, (5) per-emotion breakdown, (6) fairness audit, (7) HPO recommendations. |
| 14  | `md-menu`                       | md   | Pick run, M8a id, M8b id, replay toggle, demographics toggle, fairness threshold |
| 15  | `code-menu`                     | code | ipywidgets: run dropdown, M8A-id dropdown (latest auto-selected), M8B-id dropdown, `pipeline_replay` checkbox (default `True`), `demographics_audit` checkbox (default `True`), `M9_THIN_FIXTURE_OK` toggle for CI |
| 16  | `code-menu-fallback`            | code | Headless fallback: latest run with both `M8A-*` *and* `M8B-*` non-empty; sets `M9_SKIPPED = True` otherwise |
| 17  | `code-load`                     | code | Resolve menu → load M8a + M8b artefacts; load SPLIT-* `users.test`; load `participants.csv`; build per-user `fe_ids` map (latest FE per user) |
| 18  | `code-replay-or-read`           | code | If `pipeline_replay=True`: `replay_m6_m7_on_users(...)`; else read existing `features/FE-*/features_<W>s.parquet` + `fusion/*` filtered to `partition == "test"`. Either way, output is a uniform per-(uid, window) test-features dict. |
| 19  | `code-eval-m8a`                 | code | For each (family × strategy × window) in M8a manifest: run inference on test, score, write `m8a_test_metrics/<family>_<strategy>_<W>s.json` |
| 20  | `code-eval-m8b`                 | code | For each (arch × window) in M8b manifest: load `sequences_<W>s.npz` filtered to test partition, apply saved scaler, forward pass, score against `y_next1min`, write `m8b_test_metrics/<arch>_<W>s.json` |
| 21  | `code-fairness-audit`           | code | For each model + each demographic: slice indices, compute per-slice macro-F1, chi² on (slice × predicted_label) contingency, KS on per-emotion proba distributions across slices. Persist `fairness/<demographic>__<model_id>.csv` + flag disparate-impact (max-min > 0.10) into `fairness/summary.json` |
| 22  | `code-compare`                  | code | Build `comparison/ranking_<W>s.csv`, `flf_vs_dlf_<W>s.csv`, `family_vs_family_<W>s.csv`, `arch_comparison.csv`. Generate ranking + gap-scatter + arch-comparison figures |
| 23  | `code-hpo-recommendations`      | code | For every model row: `recommend(...)` → write `hpo_recommendations/<model_id>.json`; aggregate into a `summary.md` grouped by diagnosis (overfit / underfit / high_variance / well_fit) with the precise hyperparameter ranges to try next |
| 24  | `code-finalise`                 | code | `run_m9(run_folder, m8a_id, m8b_id, cfg) -> manifest` pure function; atomic-writes `manifest.json`, `qc.json`, `evaluation_report.html`; "Run M9" button calls it |
| 25  | `code-verify`                   | code | Re-read `manifest.json`; assert `source_tag == "m9_v1"`, every (family × strategy × W) in M8a manifest has a metrics file, every (arch × W) in M8b manifest has a metrics file, every demographic has a fairness CSV, every model has an HPO recommendation, `evaluation_report.html` > 50 KB |

## HPO recipe registry (the rule-based engine in `code-helpers-hpo-recommend`)

Diagnosis is a function of `(train_macro_f1, val_macro_f1, test_macro_f1)` — the gap pattern picks the recipe.

| Diagnosis        | Trigger                                       | RandomForest                                                | LogReg                                          | XGBoost                                                    | SVM                                              | DecisionTree                                  | KMeans/GMM (cluster-then-label)              | IsolationForest-OvR                  | M8b (BiLSTM/GRU) |
|------------------|-----------------------------------------------|-------------------------------------------------------------|-------------------------------------------------|------------------------------------------------------------|--------------------------------------------------|-----------------------------------------------|----------------------------------------------|--------------------------------------|------------------|
| `overfit`        | train − test > 0.15                           | `max_depth ∈ [5, 10]`, `min_samples_leaf ∈ [5, 10]`, drop n_estimators upper bound | `C ∈ logspace(-3,-1,5)` (stronger regularisation), `penalty="l1"` | lower `learning_rate ∈ [0.01,0.05]`, raise `min_child_weight`, add `gamma ∈ [0.1,1.0]`, `subsample ∈ [0.6,0.8]` | smaller `C ∈ [0.01,0.1]`, `kernel="linear"` first | `max_depth ∈ [3,5]`, `min_samples_split ∈ [10,20]` | raise `n_clusters` toward 26, raise `n_init`, try `covariance_type="diag"` | raise `n_estimators ∈ [200,500]`, `contamination=0.05` | raise `dropout ∈ [0.4,0.6]`, lower `hidden`, add `weight_decay ∈ [1e-3,1e-2]`, early-stop patience 3 |
| `underfit`       | train < 0.5                                   | raise `n_estimators ∈ [500,1000]`, drop `min_samples_leaf`, drop `class_weight="balanced"` if SMOTE on | `C ∈ logspace(0,2,5)`, `penalty="l2"`, larger `max_iter` | raise `n_estimators ∈ [500,1000]`, `max_depth ∈ [6,10]`, `learning_rate ∈ [0.05,0.1]` | larger `C ∈ [10,100]`, RBF kernel, tune `gamma` | drop `max_depth` cap, drop `min_samples_split` | drop `n_clusters` toward 13 (avoid spurious clusters) | drop `n_estimators`, smaller `max_samples` | raise `hidden ∈ [128,256]`, `n_layers=2`, `lr ∈ [1e-3,5e-3]`, more epochs |
| `high_variance`  | val − test > 0.10 *or* val − test < −0.10     | enable bootstrap, raise `n_estimators` for variance reduction, consider stacking with LR meta | enable l2, larger `max_iter` | `subsample=0.8`, `colsample_bytree=0.8`, k-fold averaging | RBF + smaller `gamma` | tighter `max_depth ∈ [5,8]` | raise `n_init ∈ [20,50]` | raise `n_estimators` | raise `dropout`, k-fold ensemble |
| `well_fit`       | otherwise                                     | "no change recommended; consider feature ablation" | "no change" | "no change; consider quantisation for edge" | "no change" | "no change" | "no change" | "no change" | "no change; consider INT8 quantisation" |

Plus a handful of cross-cutting hints injected when the corresponding signal is present:
- **Class-imbalance gap > 0.20** between min and max per-class F1 → "enable SMOTE strategy=`borderline`, k_neighbors=5; revisit `class_weight='balanced'`."
- **Confusion concentrated on physiological-needs pairs** (Hunger/Thirst/Toilet/Tired) → "consider a hierarchical classifier: macro head emotional vs need vs behaviour, then sub-class within group."
- **DLF beats FLF by ≥ 0.05** → "promote DLF as default; freeze per-modality models."
- **FLF beats DLF by ≥ 0.05** → "DLF combiner is the bottleneck — try `stacking_lr` combiner; or per-modality models are too weak — review feature selection per modality."
- **GRU within 0.01 of BiLSTM** at lower size/latency → "ship GRU; use BiLSTM only as research baseline."
- **Demographic disparate impact > 0.10** on any slice → "rebalance the training set per slice; or fit a per-slice calibration head; or report-only with researcher acknowledgement in M11."

The recipe entries land in `hpo_recommendations/<model_id>.json` as `[{"param": "...", "range": [..., ...], "why": "..."}]`. The narrative in `summary.md` groups all models by diagnosis class so the researcher can see "all 5 of these models overfit; here's the unified recipe."

## Data-flow validation (the "smooth and seamless" requirement)

`code-replay-m6m7` is the integration test. It enforces, on every test user:

1. Raw `combined.csv` exists and has the canonical columns (`timestamp_s, EDA_uS, BVP_nT, IBI_ms, ST_degC, ACC_X_g, ACC_Y_g, ACC_Z_g, RR_brpm, target_label, ...`).
2. M6 transforms run without throwing (filter, motion-gate, hampel) and produce a per-user preprocessed table with no NaNs in non-IBI rows.
3. M7 feature extraction with the *pinned* `selected_features_<W>s.json` produces a feature column set whose intersection with the model's `feature_names_in_` (sklearn) covers ≥ 99 % of expected features. A loud `RuntimeError` is raised if any expected feature is missing.
4. The test user's `partition` value, after feature extraction, equals `"test"`.
5. The saved `StandardScaler` inside the loaded sklearn pipeline is **transformed**, not re-fit. Asserted by inspecting `pipe.named_steps["scaler"].mean_` after load and confirming it is unchanged after inference.
6. M8b: the saved `scaler_mean/std` from `best.pt` is applied with `(X - mean) / std` on the test sequences (no `.fit()` call).

Every step that fails surfaces a `RuntimeError` with the user id and the failing contract — never a silent NaN.

## Reuse from earlier notebooks

| Helper                               | Source                              | Use in M9                                           |
|--------------------------------------|-------------------------------------|-----------------------------------------------------|
| `_atomic_write_text/df/json/bytes`   | M4 onwards                          | every M9 write                                      |
| `_auto_<prefix>_id`                  | M4 onwards                          | `_auto_m9_id` for `M9-YYYYMMDD-HHMMSS-NNNN`         |
| Sentinel-guarded headless fallback   | M4–M8                               | `M9_SKIPPED`                                        |
| `_packages_snapshot()`               | M6/M7/M8                            | extended with sklearn/torch/onnx versions           |
| `fig_to_div`/`fig_save_standalone`   | M5                                  | every M9 figure                                     |
| Dual-key `{machine, display}` JSON   | M5 onwards                          | every metrics file                                  |
| `chi2_uniform`, `ks_pairwise`        | `_build_m5_notebook.py:422`, `:468` | `code-helpers-fairness`                             |
| `BiLSTMClassifier`, `GRUClassifier`  | `_build_m8b_notebook.py:399–415`    | `code-helpers-load-models` for sequence inference   |
| M4 SPLIT-* test-user resolution      | `_build_m7_notebook.py:1639–1658`   | `code-load`                                         |
| jinja2 report-template pattern       | M5/M6/M7/M8                         | `code-helpers-report`                               |

**Lift-to-`backend/core/` candidates** (separate PR): `_atomic_write_*`, `_auto_id`, `_packages_snapshot`, plotly helpers, dual-key formatter, `chi2_uniform`, `ks_pairwise`, `EMOTION_LABELS`. M9 is the third or fourth consumer for most of these — the V3 principle 8 threshold is met. *Hold the lift PR until M9 is field-tested.*

## New dependencies

None. M9 is read-only inference + scoring + scipy.stats — every package needed is already pinned for M5/M8.

## Critical files to create / modify

**Create:**
- `backend/notebooks/_build_m9_notebook.py` (~2400 lines, mirrors `_build_m8a_notebook.py` pattern)
- `backend/notebooks/09_M9_evaluation.ipynb` (regenerated from builder; never hand-edited)
- `backend/notebooks/_test_m9_evaluation.py` (~550 lines)
- `docs/M9_plan.md` — durable copy of this plan (per `MEMORY.md` / `plan_storage.md` convention)

**Modify:**
- `backend/notebooks/ERROR_LOG.md` — add M9 row in summary, per-cell status table, reproduction snippet (now 10 notebooks)
- `CLAUDE.md` — flip M9 row from "Planned" to "Delivered — `09_M9_evaluation.ipynb`"; bump headless-check snippet 9 → 10 notebooks; add Repository-Structure entry for `eval/M9-*/`; trim "Planned Modules" to M10–M11

## Verification

1. **Build the notebook** via `py -3 -X utf8 backend/notebooks/_build_m9_notebook.py`. Writes `09_M9_evaluation.ipynb`.

2. **Headless 10-notebook check** — extend the existing 9-notebook loop to include `09_M9_evaluation.ipynb`. Expect 0 errors / 0 unfiltered stderr. Bump `timeout=1800` → `timeout=2400` if the M9 notebook needs longer on the fixture.

3. **End-to-end test** (`_test_m9_evaluation.py`) — same pattern as M8 tests:
   - Clone `RUN-20260421-091948-0001` → `RUN-20260421-TEST-M9`
   - Programmatically run M6 → M7 → M8a → M8b first (nbclient code-test-override chain) so the fixture has both classifiers and sequence models on disk
   - Inject `code-test-override` after M9's `code-menu`:
     - `M9_RUN_ID = "<fixture>"`, `M9_M8A_ID = <auto-pick latest>`, `M9_M8B_ID = <auto-pick latest>`, `M9_PIPELINE_REPLAY = True`, `M9_DEMOGRAPHICS_AUDIT = True`, `M9_THIN_FIXTURE_OK = True`, `M9_SEED = 42`
   - Execute headless
   - Disk re-checks:
     - `eval/M9-*/manifest.json` has `source_tag == "m9_v1"`, `m8a_id` + `m8b_id` non-null, `pipeline_replay == True`
     - `m8a_test_metrics/*.json` exists for every (family × strategy × W) in M8a manifest; dual-key contract enforced
     - `m8b_test_metrics/*.json` exists for every (arch × W) in M8b manifest
     - `comparison/ranking_<W>s.csv` non-empty; `flf_vs_dlf_<W>s.csv` non-empty
     - `fairness/<demographic>__<model_id>.csv` exists for at least `gender` × every model_id
     - `hpo_recommendations/<model_id>.json` exists for every model; `summary.md` non-empty
     - `evaluation_report.html` > 20 KB (loosened for thin fixture; production threshold is 50 KB)
     - `qc.json` carries `n_test_users`, `n_test_rows_per_window`, `demographic_balance`
   - Cleanup fixture in `finally:` block

4. **Interactive smoke test** — open `09_M9_evaluation.ipynb` in VS Code, run on `RUN-20260421-091948-0001` (with M8a + M8b already trained), confirm:
   - Run button rebuilds all metrics + report
   - `evaluation_report.html` opens with ranking tables, fairness heatmaps, HPO recommendations grouped by diagnosis class
   - Pipeline-replay toggle off → falls back to reading existing feature parquets and produces an identical metrics set within tolerance (1e-6 relative)

5. **Update `ERROR_LOG.md`** — add M9 row + per-cell table + reproduction snippet (10 notebooks now).

6. **Update `CLAUDE.md`** — flip M9 row to Delivered; bump 9-notebook snippet → 10; add `eval/M9-*/` subtree to repo-structure; "Planned Modules (M10 – M11)".

## Out of scope for M9 (intentional)

- **Auto-tuning / Optuna runs.** M9 emits *recommendations*. Acting on them happens in a follow-up M8a/M8b retraining run.
- **Model rollback / drift detection.** M11.
- **Live packet inference / replay harness.** M10.
- **Calibration retraining (Platt / isotonic) per demographic slice.** Recommendation only — implementation would be an M9-followup.
- **Adversarial fairness audits / counterfactual fairness.** V4+.
- **Per-emotion pairwise tournament across families.** Reporting flat ranking is enough for the MPhil deliverable.

## Why this design over alternatives considered

- **Two notebooks (eval + fairness)** — rejected; the entire fairness audit is a 4-cell extension on top of the eval skeleton. Splitting would duplicate the load + replay path. Single notebook keeps it under ~25 cells.
- **Skip pipeline replay; read existing features only** — rejected as default; the user explicitly asked for end-to-end "smooth and seamless" data flow validation. The replay path *is* the smoke test for the pipeline. Cheap-path is available behind a toggle for fast iteration.
- **Auto-trigger HPO retraining when overfit detected** — rejected; turns M9 into an M8 controller, mixes evaluation with training. Recommendations are explicit + reviewable; the researcher decides whether to retrain.
- **Bayesian fairness audit (e.g. fairlearn)** — rejected for V3; chi² + KS with Cliff's δ effect sizes is the academic-grade comparable baseline. Add fairlearn in a follow-up if reviewers ask.
- **Bake demographics into M7 features** — rejected; demographics are protected attributes, not predictive features. Joining at M9 keeps the model agnostic and makes the audit honest.
