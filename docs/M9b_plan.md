# Plan — M9b Confidence & Calibration Audit on the Best Model

## Context

M9 (`09_M9_evaluation.ipynb`) ranks every trained classifier (M8a) and sequence model (M8b) on the held-out test partition and writes `comparison/ranking_<W>s.csv` (rank=1 = best per window) and `comparison/arch_comparison.csv` (best BiLSTM/GRU per window). It scores macro-F1, balanced accuracy, AUC-ROC/PR — but it never asks the deeper question: **when the best model says "Anger with probability 0.83", does that 0.83 mean what it claims to mean?**

Three gaps this leaves open:

1. **No persisted per-row probabilities.** M9 holds `_m8a_predictions[model_id] = {y_true, y_pred, y_proba, classes, uid}` and the M8b equivalent in memory during the eval pass, but never writes them to disk (`_build_m9_notebook.py:2129, 2182`). Any downstream calibration/confidence work has to re-run inference.
2. **No calibration analysis at all.** Searching the M8a / M8b / M9 builders for `calibration`, `ECE`, `Brier`, `confidence`, `entropy`, `isotonic`, `Platt`, `reliability` returns zero hits. Probabilities are raw `predict_proba` (sklearn) and `torch.sigmoid` (M8b) outputs — never validated against empirical frequencies.
3. **No selective-prediction analysis.** A wearable that says "I'm 95% sure this is distress" should be more often right than one saying 60%. There's no risk-coverage curve, no AURC, no recommended abstention threshold, no per-emotion confidence breakdown.

**M9b closes all three gaps for the *best* model only.** It picks rank=1 per window per kind from M9's ranking files, re-runs inference (reusing M9's load + infer helpers), persists every per-row probability to parquet, and produces a `confidence_report.html` covering: per-row confidence statistics (top-1 prob, margin, entropy), calibration (ECE / MCE / Brier / NLL + reliability diagrams), selective prediction (risk-coverage curves, AURC, selective accuracy at thresholds), per-class and per-demographic confidence breakdown, and a rule-based **post-hoc calibration recommendation** (Platt vs isotonic vs identity, fit on val and scored on test).

The module is intentionally narrow: 4 audits per run (1 classifier × 2 windows + 1 sequence arch × 2 windows). Top-K can be raised via toggle; default is K=1 to keep the report focused.

## Decisions baked in

1. **One notebook, naming = M9b.** File: `09b_M9b_confidence.ipynb`. Mirrors M8a/M8b "two flavours of one module" pattern (M9a = aggregate evaluation, M9b = confidence drill on the winner). Keeps M10 / M11 reserved for real-time simulation / adaptive learning per CLAUDE.md.
2. **Audits the best model only**, not every model. Top-K toggle (`M9B_TOP_K`, default 1) for researchers who want to compare top-3 calibration profiles.
3. **Re-runs inference**, does not retroactively patch M9 to persist probabilities. Cheaper to compute (4 best models, 30 s) than to pay the M9 disk-write cost on every model. M9 stays read-mostly; M9b owns the predictions parquet.
4. **Reuses M9's inference + load helpers verbatim** (V3 principle 8 — second consumer reached, lift-to-`backend/core/` becomes a follow-up PR).
5. **Calibration recommendation is rule-based**, not auto-applied. Optional `M9B_FIT_CALIBRATOR=True` toggle actually fits Platt/isotonic on val and rescore test; default off (research deliverable, not a model-update).
6. **Dual-key `{machine, display}` JSON** propagates to every metric M9b writes.
7. **Atomic writes, auto-numbered IDs (`M9B-YYYYMMDD-HHMMSS-NNNN`), sentinel-guarded headless fallback** — same skeleton as every other V3 module.

## Inputs (what's on disk after M9)

- `data/runs/<run>/eval/M9-*/manifest.json` — points at the M8a / M8b runs that produced the rankings.
- `data/runs/<run>/eval/M9-*/comparison/ranking_<W>s.csv` — columns `rank, family, strategy, modality, window, train_macro_f1, val_macro_f1, test_macro_f1, train_test_gap, model_id`. Pick `rank == 1` per window.
- `data/runs/<run>/eval/M9-*/comparison/arch_comparison.csv` — best M8b arch per window.
- `data/runs/<run>/models/M8A-*/` and `M8B-*/` — saved pipelines / `best.pt` for inference (reused via M9's loaders).
- `data/runs/<run>/user_<uid>/features/FE-*/` — test features (reused via `assemble_test_features`).
- `data/runs/<run>/splits/SPLIT-*/manifest.json` — `global.users.{val, test}` for fitting Platt/isotonic on val and scoring on test.
- `data/runs/<run>/participants.csv` — demographics join for per-slice confidence.

## Outputs

```
data/runs/<run>/confidence/M9B-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                       # source_tag="m9b_v1", source_run, m9_id, m8a_id, m8b_id,
                                      #   best_models (list per W), top_k, fit_calibrator,
                                      #   n_test_rows_per_window, n_test_sequences_per_window,
                                      #   packages, seed, elapsed_s
  confidence_report.html              # primary deliverable
  best_models.json                    # {window: {classifier: {family, strategy, modality, model_id},
                                      #          sequence: {arch, model_id}}}
  predictions/
    m8a_<family>_<strategy>_<W>s.parquet
                                      # uid, t_start, t_end, partition, target_label,
                                      #   y_true, y_pred, top1_proba, margin, entropy,
                                      #   p_<class> ×13
    m8b_<arch>_<W>s.parquet           # uid, t_anchor, partition, y_true_<class> ×13,
                                      #   y_proba_<class> ×13, max_proba, entropy
  confidence/
    summary_<best>_<W>s.json          # dual-key per-row stats: mean/median top-1, mean entropy,
                                      #   margin distribution percentiles, n_rows
  calibration/
    metrics_<best>_<W>s.json          # dual-key ECE, MCE, Brier, NLL, n_bins; per-class
                                      #   ECE for M8b multi-label
    reliability_<best>_<W>s.csv       # bin_lo, bin_hi, n, mean_pred_prob, empirical_acc
  coverage/
    risk_coverage_<best>_<W>s.csv     # coverage_pct, abstention_threshold, accuracy_at_coverage,
                                      #   error_at_coverage
    aurc_<best>_<W>s.json             # dual-key AURC + selective_accuracy@{0.5, 0.7, 0.9}
  per_class/
    confidence_<best>_<W>s.csv        # emotion, n, mean_top1, std_top1, frac_high_conf,
                                      #   over_confident_flag (high-bin acc < bin-mid - 0.10)
  per_demographic/
    confidence_<demographic>__<best>_<W>s.csv
                                      # slice, n, mean_top1, ece, recommended_action
    summary.json                      # disparate-confidence flag per (model, demographic)
  recommendations/
    calibration_<best>_<W>s.json      # {method: "platt"|"isotonic"|"none", reason,
                                      #   pre_ece, post_ece (if fit), delta_ece}
    summary.md                        # human-readable narrative grouped by recommendation class
  fitted_calibrators/                 # only when M9B_FIT_CALIBRATOR=True
    <best>_<W>.joblib                 # the fitted Platt or IsotonicRegression
  figures/
    reliability_<best>_<W>s.html      # reliability diagram with diagonal + bin counts
    confidence_hist_<best>_<W>s.html  # top-1 confidence histogram, correct vs wrong
    margin_dist_<best>_<W>s.html      # margin (top1 - top2) distribution
    risk_coverage_<best>_<W>s.html    # accuracy vs coverage curve + AURC overlay
    per_class_confidence_<best>_<W>s.html
    per_demographic_confidence_<best>_<W>s.html
  qc.json                             # n_test_rows_per_window, n_test_sequences_per_window,
                                      #   best_model_ids, eligibility_flags
```

## Notebook cell plan (~22 cells)

| #   | id                              | type | purpose |
|-----|---------------------------------|------|---------|
|  1  | `md-intro`                      | md   | What M9b consumes (M9 rankings + M8 artefacts) and produces (predictions + calibration + recommendations) |
|  2  | `code-setup`                    | code | Imports (sklearn `LogisticRegression`, `IsotonicRegression`, scipy, plotly, jinja2); `RUNS_ROOT`, `EMOTION_LABELS`, `M9B_SOURCE_TAG="m9b_v1"`, `N_RELIABILITY_BINS=15`, `COVERAGE_THRESHOLDS=[0.5, 0.7, 0.9]` |
|  3  | `md-design`                     | md   | The 7 sections + output layout + contracts |
|  4  | `code-helpers-io`               | code | `_atomic_write_text/df/json/bytes`, `_auto_m9b_id`, `_packages_snapshot()` (extends with sklearn calibration deps) |
|  5  | `code-helpers-load`             | code | Reuse from M9 verbatim: `SoftVoteCombiner`, `StackingLRCombiner`, `load_m8a_artifacts`, `load_m8b_artifacts` (V3 principle 8 — second consumer reached). Add: `load_m9_rankings(run, m9_id) -> {window: ranking_df, arch_df}` |
|  6  | `code-helpers-best-model`       | code | `pick_best(ranking_df, top_k=1) -> [{kind, family, strategy, modality, window, model_id}]`. `pick_best_arch(arch_df, top_k=1)`. Inline self-tests covering rank=1 deterministic ordering + top-K extension |
|  7  | `code-helpers-inference`        | code | Reuse from M9 verbatim: `infer_flf`, `infer_dlf`, `infer_seq`, `assemble_test_features`. Add: `build_predictions_df(uid, t_start, t_end, partition, y_true, y_pred, y_proba, classes) -> DataFrame` (writes one parquet-friendly DataFrame with `top1_proba, margin, entropy, p_<class>` columns) |
|  8  | `code-helpers-confidence`       | code | `top1_proba(p)`, `margin_top2(p)`, `predictive_entropy(p)`. Inline self-tests on a 3×13 toy probability matrix |
|  9  | `code-helpers-calibration`      | code | `expected_calibration_error(y_true, y_pred, top1, n_bins=15) -> {ece, mce, reliability_bins}`; `brier_score_multiclass(y_true, y_proba, classes)`; `negative_log_likelihood(y_true, y_proba, classes)`. For multi-label (M8b): per-class ECE + Brier (one-vs-rest). Inline self-tests on a 3-class toy + a 2-emotion multi-label toy |
| 10  | `code-helpers-coverage`         | code | `risk_coverage_curve(y_true, y_pred, confidence) -> DataFrame`; `aurc(curve)`; `selective_accuracy_at(curve, coverage_pct)`. Inline self-tests covering monotonicity (accuracy non-decreasing as coverage decreases) |
| 11  | `code-helpers-calibrator`       | code | `fit_platt(val_top1, val_correct) -> LogisticRegression`; `fit_isotonic(val_top1, val_correct) -> IsotonicRegression`; `apply_calibrator(calibrator, top1) -> calibrated_top1`. Inline self-tests |
| 12  | `code-helpers-fairness`         | code | `confidence_per_slice(predictions_df, participants_df, field, age_brackets) -> DataFrame`. Per-slice: `n`, `mean_top1`, `ece`, recommended_action (e.g., "calibrate per-slice" if `max_ece - min_ece > 0.05`) |
| 13  | `code-helpers-recommend`        | code | `recommend_calibration(pre_ece, brier_decomp, prob_distribution) -> {method, reason}`. Rules: ECE < 0.05 → `none`; 0.05 ≤ ECE < 0.10 → `platt`; ECE ≥ 0.10 → `isotonic`; over-confident at high-prob bins → `temperature`; under-confident → `none` (don't make it worse) |
| 14  | `code-helpers-viz`              | code | `fig_reliability`, `fig_confidence_hist`, `fig_margin_dist`, `fig_risk_coverage`, `fig_per_class_confidence`, `fig_per_demographic_confidence`. Reuses `fig_to_div` / `fig_save_standalone` from M9 |
| 15  | `code-helpers-report`           | code | jinja2 template `render_m9b_report(...)` — sections: (1) summary card per window/kind, (2) per-row confidence stats, (3) reliability diagrams + ECE table, (4) risk-coverage curves + AURC, (5) per-class breakdown, (6) per-demographic audit, (7) recommendations |
| 16  | `code-menu`                     | code | ipywidgets: run dropdown (must have M9-* and M8 artefacts), `M9_ID` dropdown (latest auto-selected), `M9B_TOP_K` IntSlider (1–3, default 1), `M9B_FIT_CALIBRATOR` checkbox (default False), `M9B_DEMOGRAPHICS_AUDIT` checkbox (default True), `M9B_THIN_FIXTURE_OK` toggle for CI |
| 17  | `code-menu-fallback`            | code | Headless: latest run that has both `eval/M9-*` AND `models/M8A-*` AND `models/M8B-*` non-empty AND non-empty SPLIT test users; otherwise `M9B_SKIPPED = True` |
| 18  | `code-load`                     | code | Resolve menu → load M9 rankings, load M8 artefacts (only the best), load SPLIT test+val users, load `participants.csv` |
| 19  | `code-features-and-inference`   | code | For each (W, kind) in best models: `assemble_test_features` → `infer_flf`/`infer_dlf`/`infer_seq` → `build_predictions_df` → write `predictions/<best>_<W>s.parquet` |
| 20  | `code-confidence-and-calibration` | code | For each predictions DataFrame: compute confidence summary, ECE/MCE/Brier/NLL, reliability bins; write `confidence/`, `calibration/`, `figures/reliability_*` |
| 21  | `code-coverage`                 | code | For each predictions DataFrame: risk-coverage curve + AURC + selective_accuracy@thresholds; write `coverage/`, `figures/risk_coverage_*` |
| 22  | `code-fairness`                 | code | For each predictions DataFrame × demographics: per-slice confidence + per-slice ECE; write `per_demographic/<demographic>__<best>_<W>s.csv` + `summary.json`; flag `disparate_confidence_<demographic>` when max-min ECE > 0.05 |
| 23  | `code-recommendations`          | code | For each predictions DataFrame: `recommend_calibration(...)` → write `recommendations/calibration_<best>_<W>s.json`. If `M9B_FIT_CALIBRATOR=True`: split val partition out of predictions, `fit_platt`/`fit_isotonic` on val, apply to test, recompute post-ECE, write `fitted_calibrators/<best>_<W>.joblib`. Aggregate into `recommendations/summary.md` grouped by recommendation class |
| 24  | `code-finalise`                 | code | `run_m9b(run_folder, m9_id, cfg) -> manifest` pure function; atomic-writes `manifest.json`, `qc.json`, `confidence_report.html`; "Run M9b" button calls it |
| 25  | `code-verify`                   | code | Re-read `manifest.json`; assert `source_tag == "m9b_v1"`, every (best, W) has predictions parquet + calibration JSON + coverage JSON + recommendation JSON; `confidence_report.html` > 1.5 KB on thin fixture, > 30 KB on production |

## Calibration-recommendation rule registry (in `code-helpers-recommend`)

Diagnosis is a function of `(test_ece, test_mce, brier_decomp, high_prob_bin_accuracy)`.

| Diagnosis           | Trigger                                              | Recommended method | Why                                                               |
|---------------------|------------------------------------------------------|--------------------|-------------------------------------------------------------------|
| `well_calibrated`   | ECE < 0.05                                           | `none`             | Probabilities already match empirical frequencies                 |
| `mildly_miscalibrated` | 0.05 ≤ ECE < 0.10                                 | `platt`            | Single-parameter sigmoid is the safe rescaling for monotone bias  |
| `severely_miscalibrated` | ECE ≥ 0.10                                      | `isotonic`         | Non-parametric; fits non-monotone reliability curves              |
| `over_confident`    | High-prob bin (≥ 0.8) empirical acc < bin_mid − 0.10 | `temperature`      | Softening logits via T > 1 fixes systematic over-confidence       |
| `under_confident`   | Low-prob bin (< 0.3) empirical acc > bin_mid + 0.10  | `none`             | Recalibration would make accept-rate too aggressive — leave alone |
| `disparate_per_demographic` | max-min ECE across slices > 0.05             | `per_slice_platt`  | Single calibrator hides slice-level miscalibration                |

Cross-cutting hints (added when triggered):
- **AURC > 0.10** at full coverage → "the model has useful confidence ordering — recommend an abstention threshold at coverage where selective_accuracy first crosses 0.95."
- **margin distribution bimodal at 0** (>15% of rows have top1 ≈ top2) → "the model is genuinely uncertain on these rows; consider a 'multi-emotion' label or sequence-context fusion."
- **Predictions concentrated in one class** (one class ≥ 60% of `y_pred`) → "miscalibration may be class-imbalance leakage; revisit M8a SMOTE strategy."
- **Per-demographic disparate confidence** > 0.10 → "fit per-slice calibration head; or report-only with researcher acknowledgement in M11."

## Reuse from earlier notebooks

| Helper                              | Source (M9 builder line ranges)         | Use in M9b                                              |
|-------------------------------------|------------------------------------------|---------------------------------------------------------|
| `_atomic_write_text/df/json/bytes`  | `_build_m9_notebook.py` (M4 onwards)     | every M9b write                                         |
| `_auto_<prefix>_id`                 | M4 onwards                               | `_auto_m9b_id`                                          |
| Sentinel-guarded headless fallback  | M4–M9                                    | `M9B_SKIPPED`                                           |
| `_packages_snapshot()`              | M6/M7/M8/M9                              | extended with sklearn calibration                       |
| `fig_to_div` / `fig_save_standalone`| M5                                       | every figure                                            |
| Dual-key `{machine, display}` JSON  | M5 onwards                               | every metrics file                                      |
| `EMOTION_LABELS`                    | `_build_m9_notebook.py:52`               | every per-class breakdown                               |
| `SoftVoteCombiner`, `StackingLRCombiner` | `_build_m9_notebook.py:248–331`     | `code-helpers-load` (joblib unpickling)                 |
| `load_m8a_artifacts`, `load_m8b_artifacts` | `_build_m9_notebook.py:341–495+`  | `code-helpers-load`                                     |
| `infer_flf`, `infer_dlf`, `infer_seq` | `_build_m9_notebook.py:788–860`        | `code-helpers-inference`                                |
| `assemble_test_features`            | `_build_m9_notebook.py:612–718`          | `code-helpers-inference`                                |
| jinja2 report-template pattern      | M5/M6/M7/M8/M9                           | `code-helpers-report`                                   |

**Lift-to-`backend/core/` candidates** (separate PR, post-M9b): `_atomic_write_*`, `_auto_id`, `_packages_snapshot`, plotly helpers, dual-key formatter, `EMOTION_LABELS`, `SoftVoteCombiner`/`StackingLRCombiner`, `load_m8a_artifacts`/`load_m8b_artifacts`, `infer_flf/dlf/seq`. M9b is the second consumer for the inference + load helpers — the V3 principle 8 threshold is met. *Hold the lift PR until M9b is field-tested.*

## New dependencies

None. Calibration uses sklearn `LogisticRegression` (1D Platt) and `IsotonicRegression` — both already pinned. ECE / Brier / NLL are pure numpy + scipy.

## Critical files to create / modify

**Create:**
- `backend/notebooks/_build_m9b_notebook.py` (~1800 lines, mirrors `_build_m9_notebook.py` pattern)
- `backend/notebooks/09b_M9b_confidence.ipynb` (regenerated from builder; never hand-edited)
- `backend/notebooks/_test_m9b_confidence.py` (~400 lines)
- `docs/M9b_plan.md` — durable copy of this plan (per `MEMORY.md` plan_storage convention)

**Modify:**
- `backend/notebooks/ERROR_LOG.md` — add M9b row in summary, per-cell status table, reproduction snippet (now 11 notebooks)
- `CLAUDE.md` — add M9b row "Delivered — `09b_M9b_confidence.ipynb`"; bump headless-check snippet 10 → 11 notebooks; add Repository-Structure entry for `confidence/M9B-*/`; "all eleven notebooks `OK`"

## Verification

1. **Build the notebook** via `py -3 -X utf8 backend/notebooks/_build_m9b_notebook.py`. Writes `09b_M9b_confidence.ipynb`.

2. **Headless 11-notebook check** — extend the existing 10-notebook loop to include `09b_M9b_confidence.ipynb`. Expect 0 errors / 0 unfiltered stderr.

3. **End-to-end test** (`_test_m9b_confidence.py`) — same pattern as M9 test:
   - Clone `RUN-20260421-091948-0001` → `RUN-20260421-TEST-M9B`
   - Programmatically run M6 → M7 → M8a → M8b → M9 first via nbclient code-test-override chain (or reuse via env-toggle `M9B_TEST_REUSE_FIXTURE=1` if M9 fixture state already on disk)
   - Inject `code-test-override` after M9b's `code-menu`:
     - `M9B_RUN_ID = <fixture>`, `M9B_M9_ID = <auto-pick latest>`, `M9B_TOP_K = 1`, `M9B_FIT_CALIBRATOR = False`, `M9B_DEMOGRAPHICS_AUDIT = True`, `M9B_THIN_FIXTURE_OK = True`, `M9B_SEED = 42`
   - Execute headless
   - Disk re-checks:
     - `confidence/M9B-*/manifest.json` has `source_tag == "m9b_v1"`, `m9_id` non-null, `best_models` populated
     - `predictions/*.parquet` exists for at least one classifier-best and one sequence-best per window; row count > 0
     - `calibration/metrics_*.json` carries dual-key `ece`, `mce`, `brier`, `nll`; `reliability_*.csv` exists
     - `coverage/aurc_*.json` carries dual-key `aurc` + `selective_accuracy_0_5/0_7/0_9`
     - `per_class/confidence_*.csv` exists with one row per emotion
     - `per_demographic/<demographic>__<best>_<W>s.csv` exists for at least `gender` × every best model
     - `recommendations/calibration_*.json` carries `method` ∈ {`none`, `platt`, `isotonic`, `temperature`, `per_slice_platt`} and a non-empty `reason`
     - `recommendations/summary.md` non-empty
     - `confidence_report.html` > 1.5 KB (loosened for thin fixture; production threshold is 30 KB)
     - `qc.json` carries `n_test_rows_per_window`, `n_test_sequences_per_window`, `best_model_ids`
   - Cleanup fixture in `finally:` block (gated by `M9B_TEST_KEEP_FIXTURE=1` env-toggle)

4. **Optional production smoke test** — open `09b_M9b_confidence.ipynb` in VS Code on a real M9-completed run, flip `M9B_FIT_CALIBRATOR=True`, confirm:
   - Run button rebuilds all artefacts + report
   - `confidence_report.html` opens with reliability diagrams, risk-coverage curves, per-class breakdown
   - `fitted_calibrators/<best>_<W>.joblib` files load via joblib and reduce test ECE when applied

5. **Update `ERROR_LOG.md`** — add M9b row, per-cell status table, reproduction snippet (11 notebooks now). Bump last-checked date.

6. **Update `CLAUDE.md`** — add M9b row to status table; bump 10-notebook snippet → 11; add `confidence/M9B-*/` subtree to repo-structure; status line "all eleven notebooks `OK`".

## Out of scope for M9b (intentional)

- **Auto-applied calibration in production.** M9b emits *recommendations* and optionally fits calibrators for offline review. Wiring calibrators into the M10 inference path is a separate decision for M10/M11.
- **Full top-K coverage of every model in M8a/b.** M9b audits the rank-1 winner (and optionally rank-2/rank-3 via toggle) — a full audit of every model belongs in M9 if reviewers ask for it.
- **Bayesian / MC-dropout uncertainty.** Out of V3 scope. The deterministic point-estimate calibration here is the academic-grade comparable baseline.
- **Conformal prediction sets.** A natural V4 follow-on; not needed for the MPhil deliverable.
- **Refitting / retraining the model.** M9b never touches model weights; only post-hoc calibrators on top of frozen probabilities.

## Why this design over alternatives considered

- **Fold confidence into M9** — rejected; M9 is already 25 cells and ranks every model. Adding per-row probability persistence + reliability diagrams + recommendations would push it past 35 cells and dilute the "ranking" message. M9b is the natural spin-off.
- **Audit every M8 model** — rejected for M9b; the user explicitly said "the best model". A full reliability-of-everything audit is overkill on disk and on report length. Top-K toggle covers the "compare top-3" use case.
- **Auto-apply the recommended calibrator** — rejected; calibrators are model-update artefacts and warrant explicit researcher review before they enter the M10 real-time path. Recommendation now, application later.
- **Skip risk-coverage** — rejected; the clinical motivation ("when should the wearable abstain?") is the most actionable output for caregivers. AURC + selective_accuracy_at_thresholds is the foundation for the M10 abstention policy.
- **Skip per-demographic confidence** — rejected; M9 already established the fairness audit precedent. Per-slice ECE often differs even when per-slice macro-F1 doesn't, and that gap is exactly where calibration becomes a fairness lever.
