# Plan — M10 Post-Hoc XAI for the Best Classifier + Sequence Model

## Context

M9 ranks every M8 model on the held-out test partition; M9b drilled into the rank=1 winner per (window, kind) and asked *"is the confidence well-calibrated?"*. M10 closes the next gap: **why** does the best model produce the prediction it does?

Three concrete questions M10 answers for every rank=1 winner:

1. **Per-row** — for a specific window or 3-min lookback, which features (and for M8b, which time steps) drove the predicted emotion?
2. **Global / per-class** — across the test set, which physiological signals does the model rely on for each of the 13 emotion / behaviour states?
3. **Per-demographic** — do the same features drive predictions across verbal status, severity, age, gender? Disparate-attribution patterns expose latent bias even when M9b's calibration looked clean.

Clinical motivation: the long-term consumer is a caregiver dashboard. "Anger predicted with probability 0.83" is not actionable on its own; "Anger predicted because EDA rose 1.4 µS in the last 30 s and HRV dropped 18 ms" is.

This plan was finalised after user confirmation: (1) scope = both M8a + M8b, (2) sequence method = Integrated Gradients only, (3) no counterfactuals (V4).

## Decisions baked in

1. **Module name = M10.** File: `10_M10_xai.ipynb`. Builder: `_build_m10_notebook.py`. Test: `_test_m10_xai.py`. The originally-planned "Real-time simulation" shifts to M10a or M11 in a separate plan.
2. **Audits the same set as M9b** — rank=1 per (window × kind) pulled directly from `confidence/M9B-*/best_models.json`. 4 audits per run (1 classifier × 2 windows + 1 sequence × 2 windows). `M10_TOP_K` toggle (default 1).
3. **Family-specific tabular explainers** — TreeSHAP for `RandomForest` / `XGBoost` / `DecisionTree` (fast, exact), LinearSHAP for `LogReg`, KernelSHAP for `SVM` (sample-bounded, slow). Unsupervised winners (`KMeans` / `GMM` / `IsolationForest`) fall back to **permutation importance** (single sentence flag; SHAP on cluster-to-label mappings is not meaningful).
4. **Sequence explainer = Integrated Gradients only** (`captum.attr.IntegratedGradients`). Per-class IG against a zero baseline; 50 steps; per-row outputs a `(T × F)` attribution matrix.
5. **No counterfactuals.** Deferred to V4.
6. **Re-runs inference and re-loads features** — M9b parquet has predictions but not input rows. M10 re-reads `fusion/feature_level_<W>s.parquet` (FLF), `fusion/decision_level_inputs_<W>s/<modality>.parquet` (DLF) and `sequence_3min/sequences_<W>s.npz` (M8b) per V3 principle 3 (re-reading is cheaper than retroactively patching M9b).
7. **Reuses M9b's load + infer helpers verbatim** (V3 principle 8 — third consumer reached, lift to `backend/core/` becomes a follow-up PR).
8. **Modality rollup is the headline metric** — every per-feature attribution gets bucketed by `signal ∈ {EDA, BVP, IBI, ST, ACC, RR}` from M7's `feature_dict.csv`, so the human-facing report leads with "EDA contributed 42 % of the Anger score" rather than naming `eda_scl_slope_5s`.
9. **Atomic writes, auto-numbered IDs (`M10-YYYYMMDD-HHMMSS-NNNN`), Windows long-path prefix, sentinel-guarded headless fallback, dual-key `{machine, display}` JSON** — same skeleton as M9b.

## Inputs (what's on disk after M9b)

- `data/runs/<run>/confidence/M9B-*/best_models.json` — rank=1 per (window, kind).
- `data/runs/<run>/confidence/M9B-*/predictions/m8a_*.parquet` and `m8b_*.parquet` — drives row selection for local explanations (highest-confidence TP, highest-confidence FP, lowest-margin per class).
- `data/runs/<run>/models/M8A-*/classifiers/.../model.joblib` — supervised pipelines have `pipe.feature_names_in_` populated by `StandardScaler`. Reused via `load_m8a_artifacts`.
- `data/runs/<run>/models/M8B-*/sequence_models/<arch>/<W>s/best.pt` — joblib dict with `state_dict`, `hparams`, `n_features`, `scaler_mean`, `scaler_std`. Reused via `load_m8b_artifacts`.
- `data/runs/<run>/user_<uid>/features/FE-*/fusion/feature_level_<W>s.parquet` (FLF) and `fusion/decision_level_inputs_<W>s/<mod>.parquet` (DLF) — feature rows for tabular SHAP background + explain set.
- `data/runs/<run>/user_<uid>/features/FE-*/sequence_3min/sequences_<W>s.npz` — `X (n, T, F)`, `y_next1min (n, 13)`, `uid`, `t_anchor`, `partition` for M8b IG.
- `data/runs/<run>/user_<uid>/features/FE-*/feature_dict.csv` — `name, signal, family, modality, live_safe` columns for the modality rollup.
- `data/runs/<run>/splits/SPLIT-*/manifest.json` — `global.users.{val, test}` to scope background / explain partitions.
- `data/runs/<run>/participants.csv` — demographics join.

## Outputs

```
data/runs/<run>/xai/M10-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                       # source_tag="m10_v1", source_run, m9b_id, m9_id, m8a_id, m8b_id,
                                      #   best_models, top_k, n_background, n_explain_global,
                                      #   n_explain_local_per_class, ig_n_steps, packages, seed, elapsed_s
  xai_report.html                     # primary deliverable
  best_models.json                    # mirrored from M9b for traceability
  attributions/
    m8a_<best>.parquet                # uid, t_start, t_end, partition, target_label, y_pred,
                                      #   attr_<feature> per feature column
    m8b_<best>.parquet                # uid, t_anchor, partition, y_pred_<class>×13,
                                      #   attr_t<step>_<feature> per (T, F) cell — ~12×Fselected or 6×Fselected wide
  global/
    feature_importance_<best>.csv     # feature, mean_abs_attr, frac_total, rank
    modality_rollup_<best>.csv        # modality, sum_abs_attr, frac_total
    per_class_drivers_<best>.json     # dual-key per emotion: top-10 features by |attr| with sign
  local/
    samples_<best>.csv                # row_id, uid, t_start/t_anchor, partition, y_true, y_pred,
                                      #   selection_reason ∈ {top_conf_tp, top_conf_fp, low_margin, per_class_top}
    explanation_<best>__<row_id>.json # per-row feature attribution + ranked driver list + waterfall data
  temporal/                           # M8b only
    time_step_importance_<best>.csv   # t_step, sum_abs_attr per emotion class
    heatmap_<best>__<row_id>.csv      # (T × F) attribution matrix per locally-explained row
  per_demographic/
    attribution_<field>__<best>.csv   # slice, top-10 feature × mean_abs_attr
    summary.json                      # disparate_attribution flag per (model, demographic) when
                                      #   Jaccard(top-10 features across slices) < 0.5
  flags/
    interpretability_<best>.json      # rule-based: single_feature_dominance (max_attr_frac > 0.5),
                                      #   non_physio_feature, demographic_drift,
                                      #   sequence_recency_bias (last time step accounts for > 60 % of attribution)
    summary.md                        # narrative grouped by flag class
  figures/
    summary_beeswarm_<best>.html      # SHAP beeswarm for tabular; sparkline-style equivalent for IG
    feature_importance_<best>.html    # bar chart
    modality_rollup_<best>.html       # treemap
    per_class_drivers_<best>.html     # 13 small panels
    waterfall_<best>__<row_id>.html   # per-row waterfall
    time_step_heatmap_<best>__<row_id>.html  # M8b only
    per_demographic_<best>.html
  qc.json                             # n_background, n_explain_global, n_explain_local,
                                      #   attribution_method_per_model, ig_n_steps, elapsed_s_per_model
```

## Notebook cell plan (~26 cells)

| #   | id                                | type | purpose |
|-----|-----------------------------------|------|---------|
|  1  | `md-intro`                        | md   | What M10 consumes (M9b best_models + M8 artefacts) and produces (attributions + flags + report) |
|  2  | `code-setup`                      | code | Imports (`shap`, `captum.attr.IntegratedGradients`, plotly, jinja2); `RUNS_ROOT`, `EMOTION_LABELS`, `M10_SOURCE_TAG="m10_v1"`, `IG_N_STEPS=50`, `KSHAP_N_BACKGROUND=100`, `N_EXPLAIN_LOCAL_PER_CLASS=2` |
|  3  | `md-design`                       | md   | The 8 sections + output layout + contracts |
|  4  | `code-helpers-io`                 | code | Reuse from M9b: `_atomic_write_text/df/json`, `_long_path` (Windows long-path prefix), `_auto_m10_id`, `_packages_snapshot()` extended with shap + captum |
|  5  | `code-helpers-load`               | code | Reuse from M9b verbatim: `SoftVoteCombiner`, `StackingLRCombiner`, `load_m8a_artifacts`, `load_m8b_artifacts`, `load_participants`, `join_demographics`. Add: `load_best_models(run, m9b_id) -> dict` reading `best_models.json` |
|  6  | `code-helpers-features`           | code | Reuse `assemble_features` from M9b. Add: `assemble_sequences(run, users, window_s, partition_filter)` reading per-user `sequences_<W>s.npz`. Add: `load_feature_dict(run)` reading `feature_dict.csv` for the modality rollup |
|  7  | `code-helpers-explainer-tabular`  | code | `dispatch_tabular_explainer(pipe, family) -> {explainer, method, sample_size}`. Routing: `RandomForest`/`XGBoost`/`DecisionTree` → `shap.TreeExplainer`; `LogReg` → `shap.LinearExplainer`; `SVM` → `shap.KernelExplainer` (background sampled to `KSHAP_N_BACKGROUND`); unsupervised → `permutation_importance` fallback. Wraps `pipe[:-1].transform(X)` so SHAP sees scaled features but attributions are mapped back to original feature names. Inline self-tests on a 5-row × 4-feature toy. |
|  8  | `code-helpers-explainer-sequence` | code | `compute_ig(model, X_seq, scaler_mean, scaler_std, target_class, n_steps=50) -> np.ndarray (B, T, F)`. Wraps `(X - mean) / std` so the IG baseline is a zero-vector in the same scaled space the model trained on; un-scales attributions back to the original feature axis afterwards. Per-class loop (sigmoid output, 13 classes, IG against each emotion's logit). Inline self-test on a 2-step BiLSTM toy. |
|  9  | `code-helpers-aggregate`          | code | `global_feature_importance(attr_df) -> DataFrame`, `modality_rollup(attr_df, feature_dict) -> DataFrame`, `per_class_drivers(attr_df, y_pred, top_k=10) -> dict` |
| 10  | `code-helpers-temporal`           | code | `time_step_importance(attr_3d, target_class) -> DataFrame` (M8b only); `attr_3d → (T, F)` heatmap per row |
| 11  | `code-helpers-local-selection`    | code | `select_local_rows(predictions_df, n_per_class=2) -> DataFrame`. Selection reasons: `top_conf_tp` (highest top-1 among true positives), `top_conf_fp` (highest top-1 among wrong predictions), `low_margin` (smallest margin overall), `per_class_top` (top-1 per emotion). Outputs `samples_<best>.csv` |
| 12  | `code-helpers-fairness`           | code | `attribution_per_slice(attr_df, participants_df, field, age_brackets) -> DataFrame`. Computes top-10 feature set per slice; flags `disparate_attribution` when Jaccard(top10_slice_a, top10_slice_b) < 0.5 |
| 13  | `code-helpers-flags`              | code | `compute_flags(global_imp, modality_rollup, temporal_imp_or_None) -> dict`. Rule registry: `single_feature_dominance` (max_attr_frac > 0.5), `non_physio_feature` (top-1 feature has `signal == "metadata"`), `sequence_recency_bias` (last time step > 60 % of total |attr|), `demographic_drift` (any per-demographic Jaccard < 0.5) |
| 14  | `code-helpers-viz`                | code | `fig_beeswarm`, `fig_feature_importance_bar`, `fig_modality_treemap`, `fig_per_class_panels`, `fig_waterfall_row`, `fig_time_step_heatmap`, `fig_per_demographic`. Reuses `fig_to_div` / `fig_save_standalone` from M9b |
| 15  | `code-helpers-report`             | code | jinja2 template `render_m10_report(...)` — sections: (1) summary card per (window × kind), (2) global feature importance + modality rollup, (3) per-class drivers, (4) local explanations (waterfalls + heatmaps), (5) per-demographic comparison, (6) interpretability flags |
| 16  | `code-menu`                       | code | ipywidgets: run dropdown (must have M9B-* and M8 artefacts), `M9B_ID` dropdown (latest auto-selected), `M10_TOP_K` IntSlider (1–3, default 1), `M10_N_BACKGROUND` IntSlider (50–500, default 100), `M10_N_EXPLAIN_LOCAL_PER_CLASS` IntSlider (1–5, default 2), `M10_DEMOGRAPHICS_AUDIT` checkbox (default True), `M10_THIN_FIXTURE_OK` toggle for CI |
| 17  | `code-menu-fallback`              | code | Headless: latest run that has `confidence/M9B-*` AND `models/M8A-*` AND `models/M8B-*` non-empty AND non-empty SPLIT test users; otherwise `M10_SKIPPED = True` |
| 18  | `code-load`                       | code | Resolve menu → load best_models → load M8 artefacts → load test features (FLF + DLF + sequences) → load `participants.csv` + `feature_dict.csv` |
| 19  | `code-attr-tabular`               | code | For each best classifier: dispatch_tabular_explainer → compute attributions on test rows → write `attributions/m8a_<best>.parquet` |
| 20  | `code-attr-sequence`              | code | For each best sequence model: compute_ig per (row × class) → write `attributions/m8b_<best>.parquet` (long-form: row × t_step × feature × class) |
| 21  | `code-aggregate`                  | code | For each model: global_feature_importance + modality_rollup + per_class_drivers → write `global/`, `figures/{summary_beeswarm,feature_importance,modality_rollup,per_class_drivers}_<best>.html` |
| 22  | `code-local`                      | code | For each model: select_local_rows → per-row attribution detail → write `local/explanation_<best>__<row_id>.json`, `figures/waterfall_<best>__<row_id>.html`, `figures/time_step_heatmap_<best>__<row_id>.html` (M8b only) |
| 23  | `code-fairness`                   | code | For each model × demographic: attribution_per_slice → write `per_demographic/<field>__<best>.csv`, `summary.json` |
| 24  | `code-flags`                      | code | For each model: compute_flags → write `flags/interpretability_<best>.json`, aggregate `flags/summary.md` grouped by flag class |
| 25  | `code-finalise`                   | code | `run_m10(run_folder, m9b_id, cfg) -> manifest` pure function; atomic-writes `manifest.json`, `qc.json`, `xai_report.html`; "Run M10" button calls it |
| 26  | `code-verify`                     | code | Re-read `manifest.json`; assert `source_tag == "m10_v1"`, every (best, W) has attributions parquet + global CSV + modality rollup + flags JSON; `xai_report.html` > 1.5 KB on thin fixture, > 30 KB on production |

## Interpretability-flag rule registry (in `code-helpers-flags`)

| Flag                         | Trigger                                              | Why it matters                                          |
|------------------------------|------------------------------------------------------|---------------------------------------------------------|
| `single_feature_dominance`   | one feature accounts for > 50 % of \|attribution\|   | Model collapses to a near-univariate rule; brittle to that signal's quality |
| `non_physio_feature`         | top-1 feature has `signal ∈ {metadata, time}`        | Model leverages event timing or partition leakage rather than physiology |
| `modality_imbalance`         | one of {EDA, BVP, IBI, ST, ACC, RR} > 60 % of total  | Model effectively unimodal; lose that sensor → silent regression |
| `sequence_recency_bias`      | last time step contributes > 60 % of \|attr\| (M8b)  | The 3-min lookback is being squandered; the model behaves as a 15s/30s window classifier |
| `disparate_attribution`      | Jaccard(top-10) < 0.5 between any two demographic slices | Model relies on different physiology for different subgroups — fairness signal even when calibration is fine |
| `attribution_disagrees_with_pred` | top driver has opposite sign to predicted class | Sanity-check: contradiction often means a SHAP-vs-model-bug or a sign-flipped feature |

Cross-cutting hints (added to `flags/summary.md` when triggered): "for `single_feature_dominance`, recommend sensor-redundancy training in M11"; "for `sequence_recency_bias`, consider shorter-lookback sequence training (saves params, no quality loss)"; "for `disparate_attribution`, fit per-slice calibrators (M9b's `per_slice_platt` recommendation already covers calibration; M10 confirms attribution differs too)".

## Reuse from earlier notebooks

| Helper                                       | Source                                                    | Use in M10                                  |
|----------------------------------------------|-----------------------------------------------------------|---------------------------------------------|
| `_atomic_write_*`, `_long_path`, `_auto_<prefix>_id` | M9b builder (`_build_m9b_notebook.py`)            | every M10 write                             |
| Sentinel-guarded headless fallback            | every V3 builder                                         | `M10_SKIPPED`                               |
| `_packages_snapshot()`                        | M9b                                                      | extended with shap + captum                 |
| Dual-key `{machine, display}` formatter       | M5 onwards                                               | every metric file                           |
| `EMOTION_LABELS`                              | `_build_m9_notebook.py:52`                               | every per-class breakdown                   |
| `SoftVoteCombiner`, `StackingLRCombiner`      | `_build_m9_notebook.py:248–331` (mirrored in M9b)        | `code-helpers-load` (joblib unpickling)     |
| `load_m8a_artifacts`, `load_m8b_artifacts`    | `_build_m9_notebook.py` (mirrored in M9b)                | `code-helpers-load`                         |
| `assemble_features` (with `partition_filter`) | M9b                                                      | `code-helpers-features` (FLF + DLF rows)    |
| `load_participants`, `join_demographics`, `_age_bracket` | M9b                                           | `code-helpers-fairness`                     |
| `fig_to_div` / `fig_save_standalone`          | M5                                                       | every figure                                |
| jinja2 report template pattern                | M5/M6/M7/M8/M9/M9b                                       | `code-helpers-report`                       |

**Lift-to-`backend/core/` candidates** (separate PR, post-M10): `_atomic_write_*`, `_long_path`, `_auto_id`, `_packages_snapshot`, plotly helpers, dual-key formatter, `EMOTION_LABELS`, `SoftVoteCombiner`/`StackingLRCombiner`, `load_m8a_artifacts`/`load_m8b_artifacts`, `assemble_features`. M10 is the **third** consumer for the load + features helpers — V3 principle 8 threshold is comfortably met. *Hold the lift PR until M10 is field-tested.*

## New dependencies

Two additions to `backend/pyproject.toml`:

- `shap >= 0.45.0` — TreeSHAP / LinearSHAP / KernelSHAP. Pure-python; no native build issue on Windows.
- `captum >= 0.7.0` — IntegratedGradients for PyTorch. Already a transitive dep of torch in some envs but pinning is cleaner.

`scikit-learn.inspection.permutation_importance` is the unsupervised fallback — no new install.

## Critical files to create / modify

**Create:**
- `backend/notebooks/_build_m10_notebook.py` (~2000 lines, mirrors `_build_m9b_notebook.py` pattern)
- `backend/notebooks/10_M10_xai.ipynb` (regenerated from builder; never hand-edited)
- `backend/notebooks/_test_m10_xai.py` (~450 lines)
- `docs/M10_plan.md` — durable copy of this plan (per `MEMORY.md` plan_storage convention)

**Modify:**
- `backend/pyproject.toml` — add `shap` + `captum` to dependencies
- `backend/notebooks/ERROR_LOG.md` — add M10 row in summary, per-cell status table, e2e description, reproduction snippet (now 12 notebooks)
- `CLAUDE.md` — add M10 row "Delivered — `10_M10_xai.ipynb`"; bump headless-check snippet 11 → 12 notebooks; add Repository-Structure entry for `xai/M10-*/`; "all twelve notebooks `OK`"; update Status table to mark M10 delivered (and shift "Real-time simulation" to M11 — Adaptive Learning becomes M12, or rename and renumber once user confirms direction)

## Verification

1. **Build the notebook** via `py -3 -X utf8 backend/notebooks/_build_m10_notebook.py`. Writes `10_M10_xai.ipynb`.

2. **Headless 12-notebook check** — extend the existing 11-notebook loop to include `10_M10_xai.ipynb`. Expect 0 errors / 0 unfiltered stderr.

3. **End-to-end test** (`_test_m10_xai.py`) — same pattern as M9b test:
   - Clone `RUN-20260421-091948-0001` → `RUN-20260421-TEST-M10`
   - Programmatically run M6 → M7 → M8a → M8b → M9 → M9b first via nbclient code-test-override chain (or reuse via env-toggle `M10_TEST_REUSE_FIXTURE=1` if upstream fixture state already on disk)
   - Inject `code-test-override` after M10's `code-menu`:
     - `M10_RUN_ID=<fixture>`, `M10_M9B_ID=<auto-pick latest>`, `M10_TOP_K=1`, `M10_N_BACKGROUND=20` (thin), `M10_N_EXPLAIN_LOCAL_PER_CLASS=1` (thin), `M10_DEMOGRAPHICS_AUDIT=True`, `M10_THIN_FIXTURE_OK=True`, `M10_SEED=42`
   - Execute headless
   - Disk re-checks:
     - `xai/M10-*/manifest.json` has `source_tag=="m10_v1"`, `m9b_id` non-null, `best_models` populated
     - `attributions/m8a_*.parquet` and `attributions/m8b_*.parquet` exist for at least one classifier-best and one sequence-best per window; row count > 0; `attr_<feature>` columns present
     - `global/feature_importance_*.csv` and `global/modality_rollup_*.csv` exist; `per_class_drivers_*.json` carries dual-key per emotion
     - `local/samples_*.csv` exists with at least one row per `selection_reason ∈ {top_conf_tp, low_margin, per_class_top}`
     - `temporal/time_step_importance_*.csv` exists for the M8b best models
     - `per_demographic/<field>__*.csv` exists for at least `gender` × every best model; `summary.json` carries `disparate_attribution_<demographic>` flags
     - `flags/interpretability_*.json` carries flag list (may be empty); `flags/summary.md` non-empty
     - `xai_report.html` > 1.5 KB (loosened for thin fixture; production threshold is 30 KB)
     - `qc.json` carries `n_background`, `n_explain_global`, `attribution_method_per_model`, `elapsed_s_per_model`
   - Cleanup fixture in `finally:` block (gated by `M10_TEST_KEEP_FIXTURE=1` env-toggle)

4. **Optional production smoke test** — open `10_M10_xai.ipynb` in VS Code on a real M9b-completed run, default toggles, confirm:
   - Run button rebuilds all artefacts + report
   - `xai_report.html` opens with beeswarm, modality treemap, per-class driver panels, waterfall(s), time-step heatmap (M8b)
   - `flags/summary.md` reads cleanly to a non-technical caregiver

5. **Update `ERROR_LOG.md`** — add M10 row, per-cell status table, reproduction snippet (12 notebooks now). Bump last-checked date.

6. **Update `CLAUDE.md`** — add M10 row to status table; bump 11-notebook snippet → 12; add `xai/M10-*/` subtree to repo-structure; status line "all twelve notebooks `OK`".

## Out of scope for M10 (intentional)

- **Counterfactual explanations.** User-confirmed defer to V4 / future M10b.
- **Auto-applied explanations in production / dashboard wiring.** M10 emits explanations for offline review; the M11 caregiver dashboard or M11+ adaptive-learning module decides what surfaces.
- **Top-K coverage of every M8 model.** M10 audits the rank=1 winner (and rank-2/-3 via toggle) — a full audit of every model belongs in M9 if reviewers ask.
- **Sequence attention / model-internal interpretability.** BiLSTM/GRU has no attention layer; IG is the right tool, not attention rollout.
- **Real-time inference simulation.** The originally-planned M10 "Real-time simulation" shifts to M11 in a separate plan, after M10 ships.
- **SHAP for unsupervised winners.** KMeans/GMM/IF fall back to permutation importance with a single-line note; SHAP on cluster-to-label mappings is research-grade and not generally meaningful.

## Why this design over alternatives considered

- **One unified SHAP pipeline for everything (KernelSHAP on M8b too)** — rejected; KernelSHAP on a 12 × F sequence is O(N · n_perm · n_features) and would dominate runtime. captum.IG on the differentiable model is the right tool.
- **Skip M8a XAI** — rejected; user confirmed both. Tabular SHAP is fast (TreeSHAP on RF/XGB is sub-second) and the per-window classifier is what the realtime path will actually consume.
- **Persist features in M9b retroactively** — rejected; M9b is sealed (delivered, e2e green). Re-reading FLF/DLF parquet from M7 takes < 1 s per user.
- **Counterfactual generation** — rejected by user; defer to V4. Fits naturally as a sister notebook M10b alongside M9/M9b precedent.
- **Lift load+infer helpers to `backend/core/` first** — rejected for now; threshold is met but field-testing M10 first reduces churn. Lift PR is a separate, focused change.
