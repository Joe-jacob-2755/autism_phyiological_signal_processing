# Plan — M5: Exploratory Data Analysis (Backfilled)

> **Backfill note:** M5 was the first module under V3 to ship with a formal plan in conversation, but the plan was never persisted to disk. This document is reconstructed from `_build_m5_notebook.py` + `_build_m5_notebook_part2.py` + `_test_m5_eda.py` + `M5_Test_Breakdown.docx`.

## Context

M5 audits an annotated run end-to-end and emits a self-contained interactive HTML report (~4 MB) plus structured JSON / CSV for downstream consumption. It is **read-only** with respect to M1–M4 outputs and produces only `eda/EDA-*/`. M5 is where the dual-key `{machine, display}` JSON contract lands: every numeric metric is written as `{"machine": <raw>, "display": "<formatted with units>"}` so automation reads `.machine` while the HTML report and any human-facing surface reads `.display` without re-formatting.

M5 covers eight analytical sections: Univariate, Bivariate (signal × emotion + signal × demographic), Multivariate / Correlation, Temporal (drift, PSD, post-event recovery, baseline drift), Qualitative narratives, Per-user deep dives, Per-emotion deep dives, Statistical-test catalogue.

## Inputs

Any annotated run with `>= 1` eligible user (annotation flag + `combined.csv` present):

- M2 `--annotated` runs (`combined.csv` carries `target_label`),
- M3 overlay runs (`user_<uid>/annotated/combined.csv` + `events_m3.csv`),
- Optionally an M4 `SPLIT-*` manifest is recorded as `source_split` for traceability — but M5 doesn't filter on partition.

## Outputs

```
<run>/eda/EDA-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                  # source_tag="m5_v1", source_run, source_split (optional), config, packages, seed, eligible_users
  report.html                    # primary deliverable (~4 MB, plotly via cdn, jinja2 templated)
  stats/
    descriptive.json             bivariate.json        correlations.json
    temporal.json                recovery.json         quality_flags.json
  tables/
    label_balance.csv            demographic_balance.csv   per_user_summary.csv
    event_index.csv              event_recovery.csv        baseline_drift.csv
  figures/                       # ≥30 standalone interactive .html files
    timeline_user_*.html         box_*.html         kde_*.html         psd_*.html
    recovery_cdf_*.html          correlation_heatmap.html
    pca_biplot.html              tsne_embedding.html
    sunburst_categories.html     sankey_emotion_transitions.html
    demographic_balance.html     health_gauge_user_*.html
```

Every numeric leaf in `stats/*.json` follows the dual-key contract.

## Decisions baked in

1. **Dual-key JSON contract.** Every numeric leaf is `{"machine": <raw float/int>, "display": "<formatted string with units>"}`. Originated in M5; carried through M6 onwards.
2. **14-test statistical catalogue with FDR correction.** Shapiro–Wilk, Chi² goodness-of-fit, Chi² independence, Kruskal–Wallis, Mann–Whitney U, Levene, KS two-sample, Pearson r, Spearman ρ, mutual information, KW on recovery time, MWU on late shift, Levene drift gate, Benjamini–Hochberg FDR. Full breakdown in [`M5_Test_Breakdown.docx`](M5_Test_Breakdown.docx).
3. **Recovery dynamics via MAD baseline.** Pre-event median + MAD baseline → walk forward → first time the rolling 5 s median returns to within `k × MAD` and stays there ≥ 10 s. Status classifier: `recovered` / `elevated_persistent` / `depressed_persistent` / `oscillating` / `non_recovered`.
4. **Baseline drift gate combines two signals.** Sliding 5-min windows; re-baseline trigger fires only when median drift > `k_drift × MAD_anchor` **AND** Levene's variance test rejects equality at `p < 0.05`. Avoids false positives from heteroscedasticity alone.
5. **Effect sizes always reported alongside p-values.** Kruskal–Wallis → η²; MWU → rank-biserial r; Chi² → Cramér's V; KS → Cliff's δ. Honours V3 principle "always report effect sizes alongside p-values".
6. **t-SNE included, gated by `M5_ENABLE_TSNE` (default on).** Other dimensionality-reduction methods (UMAP, ADF stationarity, ETA, spectrograms) explicitly deferred per scope.
7. **Both per-user *and* per-emotion full sections** with sticky-TOC anchor links. Not split into separate notebooks.
8. **Headless fallback** scans for the most recent annotated run with ≥ 1 eligible user; if none qualify it sets `M5_SKIPPED = True` and every downstream cell becomes a no-op.
9. **Pure-function `run_m5(...)` core** in `code-finalise` — widgets only set globals; e2e test calls the function directly.

## Notebook cell layout (~28 cells)

| Section | Cells |
|---------|-------|
| Setup / helpers | `code-setup`, `code-helpers-stats` (14 tests + inline self-tests), `code-helpers-viz`, `code-helpers-narrative`, `code-helpers-report` (jinja2) |
| Menu             | `code-menu`, `code-menu-fallback` |
| Ingest / gate   | `code-load`, `code-eligibility` |
| §A Descriptive  | `code-descriptive` |
| §B Bivariate    | `code-bivariate` |
| §C Multivariate | `code-multivariate` (PCA + t-SNE) |
| §D Temporal     | `code-temporal` (D1–D4 drift, PSD, autocorr) |
| §D Qualitative  | `code-qualitative` (D5 recovery + D6 sustained shift + D7 baseline-drift cadence + per-user / per-emotion narratives) |
| §E Tests        | `code-tests` (master loop with FDR) |
| Finalise / verify | `code-finalise` (`run_m5(...)`, atomic write), `code-verify` (re-reads manifest + every stats/tables/figure) |

## Verification

**E2E test** — [`_test_m5_eda.py`](../backend/notebooks/_test_m5_eda.py):

- Clones `RUN-20260421-091948-0001` (2-user annotated) into `RUN-20260421-TEST-M5FIX`.
- Injects `code-test-override` after `code-menu` forcing `M5_MODE="run"`, `M5_RUN_ID=<fixture>`, `M5_SEED=42`, `M5_ENABLE_TSNE=True`.
- Asserts: manifest `source_tag=="m5_v1"`, `source_run==<fixture>`, `seed==42`, `enable_tsne==True`, non-empty `eligible_users`, packages + config blocks present; `report.html` > 50 KB (actual ~4.3 MB); every `stats/*.json` (6 files) non-empty; `descriptive.json` has a `per_signal` row for every combined-signal (EDA/BVP/IBI/ST/RR); `bivariate.json` has at least one Kruskal-Wallis entry under `signal_x_emotion`; every `tables/*.csv` (6 files) exists; `per_user_summary.csv` has one row per eligible user; every `figures/*.html` (≥ 30 files) is non-empty.
- Tolerates `FutureWarning` / `UserWarning` / `RuntimeWarning` / `DeprecationWarning` stderr noise from sklearn's t-SNE.
- **Last result:** ALL CHECKS PASSED.

## Out of scope

- **ETA, spectrograms, ADF stationarity, UMAP** — explicitly deferred per user-confirmed scope.
- **Real-time monitoring dashboards.** M5 is offline audit; live visualisation belongs to M11.
- **Automated anomaly detection for production QC.** M6 is the cleaning module; M5 only flags.
- **Cross-run comparison.** M5 audits one run at a time; multi-run cohort comparison is out of scope.
