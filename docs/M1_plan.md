# Plan — M1: Data Acquisition Viewer (Backfilled)

> **Backfill note:** M1 was the first module shipped under V3 and was built without a plan-mode plan. This document is reconstructed from the notebook on disk (`backend/notebooks/01_M1_basics.ipynb`) and matches the contract used by every downstream module that consumes raw runs.

## Context

M1 is the read-only entry point for inspecting runs already on disk. It defines the canonical on-disk run layout that M2 produces and every later module consumes. M1 itself does not write any new artefacts — it lists `data/runs/`, picks a run, summarises per-user metadata, and plots signal traces on a shared 64 Hz timeline with wall-clock x-axis. It also defines the in-memory `PipelinePacket` schema that the future live-data path (M11) will replay through M7's `compute_features_window`.

## Inputs

Any folder under `data/runs/RUN-*/` produced by M2 (or another acquisition source matching the same contract):

- `RUN-*/user_<uid>/{EDA,BVP,IBI,ST,ACC,RR}.csv` — per-signal native-rate traces.
- `RUN-*/user_<uid>/combined.csv` — all channels forward-filled to 64 Hz on a shared timeline; carries `target_label` when the run is annotated.
- `RUN-*/user_<uid>/metadata.json` — `run_id`, `acquired_at` (ISO-8601 UTC), `acquisition_source`, `is_annotated`, demographics block.
- `RUN-*/events.csv` (optional) — event schedule.
- `RUN-*/participants.csv` (optional) — demographics summary across users.

## Outputs

**None — read-only.** M1 renders interactive plots in the notebook and demonstrates the PipelinePacket round-trip, but it does not persist any new files. The contract M1 defines is consumed (not extended) by M2/M3/M4/M5/M6/M7.

## Decisions baked in

1. **Wall-clock x-axis on every plot.** `session_start` from `metadata.json` plus elapsed seconds — researchers see real dates/times, not numeric seconds.
2. **Forward-fill to 64 Hz combined.** Slow sensors (EDA/ST 4 Hz, RR 1 Hz, ACC 32 Hz) are forward-filled (step-like), not interpolated, to preserve native sample-and-hold semantics.
3. **`is_annotated` derived from `target_label` presence**, not a separate flag — single source of truth.
4. **Provenance stamps in `metadata.json`:** `run_id`, `acquired_at`, `acquisition_source` — every later artefact carries `source_run` pointing back here.
5. **`PipelinePacket` is the in-memory schema** (timestamp, six signal arrays, optional event schedule, metadata block). M11 / live data will produce these without going through disk.
6. **Atomic export pattern.** Even though M1 is read-only, the round-trip cell demonstrates the `.tmp` + `os.replace` write pattern that every later module reuses verbatim.
7. **Independent RNG for the menu.** Menu choices use a different seed than science — re-running the menu picks different defaults while deterministic signal generation stays reproducible.

## Notebook cell layout

| #  | Cell ID            | Purpose                                              |
|----|--------------------|------------------------------------------------------|
| 0  | `code-00`          | Setup (imports, RUNS_ROOT)                           |
| 1  | (menu, auto-id)    | Researcher run picker                                |
| 2  | `code-01`          | Signal specs (rates, units, ranges)                  |
| 3  | `code-02-config`   | Resolution config (durations, sample rates)          |
| 4  | `code-02-signals`  | Per-signal CSV reader                                |
| 5  | `code-02-combined` | Build 64 Hz combined frame (forward-fill)            |
| 6  | `code-03`          | `PipelinePacket` dataclass definition                |
| 7  | `code-04`          | Wrap on-disk run into PipelinePacket                 |
| 8  | `code-05-runid`    | Mint / parse `RUN-*` ID from folder name             |
| 9  | `code-05-export`   | Round-trip atomic write to disk (demo)               |
| 10 | `code-06`          | Reload from disk and assert columns/dtypes match     |
| 11 | `code-07`          | Plot per-signal traces on wall-clock timeline        |

## Verification

No formal `_test_m1_*.py` exists — M1 is read-only and the round-trip proof inside the notebook (cell 9 → cell 10) is the contract test. The headless 12-notebook check executes M1 every run and asserts no errors / no unfiltered stderr.

## Out of scope

- **Device streaming.** Live E4 / EmbracePlus packet ingestion is M11.
- **Multi-user comparative views.** A `M1_multi_user.ipynb` is planned; the current notebook focuses on a single picked run.
- **FastAPI / Typer surface.** Returns once V3 modules are extracted into `backend/<module>/` packages.
