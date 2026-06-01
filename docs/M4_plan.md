# Plan — M4: Data Splitting (Backfilled)

> **Backfill note:** M4 was built without a plan-mode plan. This document is reconstructed from `backend/notebooks/_build_m4_notebook.py` and `_test_m4_split.py`.

## Context

M4 partitions an annotated run into train / val / test for the two training paradigms M8 supports:

- **Global splits** — by-user partitioning to measure generalisation to *unseen children*.
- **Per-user splits** — within-user temporal partitioning (60 / 20 / 20) to measure *past-predicts-future* on a single child.

For each family, M4 emits **7 views**: 1 multimodal (all six channels in one frame) + 6 unimodal (one per signal). Downstream M7/M8 pick whichever view fits the architecture they're training. M4 also scaffolds the sliding-window producer that M7 will eventually consume — `WindowConfig` is recorded in every view manifest at `windowing.status="scaffolded"` even when no `.npz` files are produced yet.

## Inputs

Any annotated run on disk:

- M2 `--annotated` runs (`RUN-*/user_<uid>/combined.csv` carries `target_label`), or
- M3 overlay runs (`RUN-*/user_<uid>/annotated/combined.csv`) — M4 prefers the M3 overlay when present.

**Eligibility gate:** requires `>= MIN_USERS_FOR_GLOBAL` (= 5) annotated users. Headless fallback sets `M4_SKIPPED = True` if no run qualifies; interactive users explicitly picking a thin run get a loud `RuntimeError`.

## Outputs

```
<run>/splits/SPLIT-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                  # source_tag="m4_v1", source_run, strategy, user_assignment, windowing
  global/
    multimodal/{train,val,test}.csv + manifest.json
    EDA/      ...
    BVP/      ...   (one folder per signal — 6 unimodal views)
    IBI/      ...
    ST/       ...
    ACC/      ...
    RR/       ...
  per_user/
    user_001/multimodal/...      (7 views × N users)
    user_002/...
    ...
```

Every view manifest records `stage`, `phases` (per-partition row counts), and `windowing.status="scaffolded"`.

## Decisions baked in

1. **Eligibility gate ≥ 5 users.** Smaller cohorts hit the per-user path only; global splits are gated to avoid leakage from vanishingly small train/val/test partitions.
2. **Two strategies — random (default) + stratified (scaffolded).** Stratified emits a documented `UserWarning("apply_stratified_split: scaffolded only")` and records `strategy="stratified"` in the manifest, so downstream code can branch but the science is implementation-pending.
3. **7 views per family** — 1 multimodal + 6 unimodal — so M8 can train per-modality baselines and FLF / DLF fusion architectures off the same SPLIT folder.
4. **`WindowConfig` always recorded as scaffolded.** The actual sliding-window emission is M7 territory; M4 stamps the config so the audit trail starts here.
5. **Per-user splits are temporal**, not random — last 20 % of the user's timeline is test. Avoids same-day leakage that random within-user splits would create.
6. **Global splits are disjoint by user** — no user appears in two partitions of the global view. Verified by the e2e test.
7. **Atomic writes everywhere**, auto-numbered SPLIT IDs, sentinel-guarded headless fallback — same V3 skeleton as every other module.

## Notebook cell layout

| #   | Cell ID               | Purpose                                                            |
|-----|-----------------------|--------------------------------------------------------------------|
|  1  | `code-setup`          | Imports + RUNS_ROOT + MIN_USERS_FOR_GLOBAL                         |
|  3  | `code-helpers`        | `apply_stratified_split` stub, `WindowConfig`, view builders + inline self-tests |
|  5  | `code-menu`           | Ratios, strategy, windowing toggles                                |
|  6  | `code-menu-fallback`  | Scans for ≥5-user run; sets `M4_SKIPPED` otherwise                 |
|  7  | `code-load`           | Reads annotated combined.csv (M3 overlay if present, else M2 raw)  |
|  9  | `code-eligibility`    | Loud `RuntimeError` if < 5 users + interactive mode                |
| 11  | `code-global`         | Build 7 global views                                               |
| 13  | `code-per-user`       | Build 7 per-user views per user                                    |
| 14  | `code-finalise`       | `auto_split_id`, atomic manifest write, `run_m4(...)` pure function|
| 15  | `code-verify`         | Re-reads every view manifest; asserts row conservation + disjointness |

## Verification

**E2E test** — [`_test_m4_split.py`](../backend/notebooks/_test_m4_split.py):

- Builds a 6-user fixture by cloning `RUN-20260420-195402-0001` round-robin (uid → source uid).
- Injects `code-test-override` after `code-menu` forcing `M4_MODE="run"`, `M4_WINDOW_CFG.enabled=True`, `M4_STRATEGY="random"` then `="stratified"`.
- Asserts: top-level `manifest.json` carries `source_run` / `source_tag="m4_v1"` / `strategy` / `windowing`; exactly 7 global views + 42 per-user views (6 users × 7) all with `train.csv` / `val.csv` / `test.csv` / `manifest.json`; every view manifest records `windowing.status=="scaffolded"`; row conservation on the global multimodal view (`92160 == 92160`); disjoint by-user split; stratified pass emits `UserWarning("stratified")` and records `strategy="stratified"`.
- **Last result:** ALL CHECKS PASSED.

## Out of scope

- **Actual sliding-window `.npz` emission.** Deferred to M7 (which reads M4's SPLIT manifest to scope train/val/test users).
- **Stratified emotion-balanced splits.** Scaffolded; `apply_stratified_split` emits `UserWarning` and falls back to random.
- **Adaptive ratio adjustment.** The 60/20/20 ratios are fixed; class-imbalance-aware ratio tuning is a future research item.
