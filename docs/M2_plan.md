# Plan — M2: Synthetic Signal Generation (Backfilled)

> **Backfill note:** M2 was built without a plan-mode plan. This document is reconstructed from `backend/notebooks/02_M2_signal_generation.ipynb` and matches the contract every later module consumes.

## Context

M2 generates realistic emotion-conditioned E4-style wearable traces with optional event labels. It is the producer of every `RUN-*/` folder used by M3/M4/M5/M6/M7 in development and CI. Signals are physiologically informed: EDA / heart-rate reactivity scales with autism severity; emotion and demographic profiles are baked into per-emotion signal response templates. M2 is the only module in the V3 pipeline that writes whole runs from scratch — M3 onwards only ever produce overlays.

## Inputs

**None — M2 is a generator.** The researcher menu sets:

- `n_users` — how many participants to synthesise.
- `duration_s` — per-user session length.
- `events_per_user` — how many emotion events to schedule.
- `event_duration_s` — average event window length.
- `--annotated` flag — whether to write `target_label` into `combined.csv`.
- Optional `seed` — for deterministic regeneration.

## Outputs

```
data/runs/RUN-YYYYMMDD-HHMMSS-NNNN/
  events.csv                     # start_s, end_s, emotion, user_id (per event)
  participants.csv               # uid + demographics for every synthesised user
  user_<uid>/
    EDA.csv  BVP.csv  IBI.csv  ST.csv  ACC.csv  RR.csv
    combined.csv                 # all channels forward-filled to 64 Hz; carries target_label when --annotated
    metadata.json                # source_tag (implied), run_id, acquired_at, demographics, is_annotated
```

Run IDs are auto-numbered: `RUN-YYYYMMDD-HHMMSS-NNNN` with `-NNNN` incremented per second so two researchers running M2 in the same second still get distinct folders.

## Decisions baked in

1. **Auto-numbered run IDs (`RUN-YYYYMMDD-HHMMSS-NNNN`).** Existing folders are never overwritten; the suffix bumps until a free name is found.
2. **Reactivity multipliers by autism severity:** Low = 1.0×, Medium = 1.3×, Severe = 1.6× on EDA / heart-rate responses to events. Locks in the clinical motivation: severer reactivity → larger physiological excursion.
3. **Per-emotion response templates.** Each of the 13 target states (10 emotions + 3 behavioural) has a baked-in signal response profile (e.g. Fear → HR spike + EDA rise + ST drop; Hunger → gradual EDA baseline elevation; SIB → high-intensity ACC + EDA).
4. **SQI annotation on every row** — placeholder for real signal-quality QC (M5 audits this column; M6 cleans on it).
5. **64 Hz combined.csv** via forward-fill resampling from native rates — same rule M1 uses for round-trip parity.
6. **Demographic distribution targets.** Gender 75 / 22 / 3 (M / F / NB), verbal status 55 / 25 / 20 (verbal / minimally verbal / non-verbal), comorbidity 70 / 30, ethnicity UK-population-weighted, age uniform 5–15 — sampled with the menu's RNG.
7. **Headless fallback defaults:** when no menu choice was made, runs with `n_users=2`, `duration_s=240`, `seed=42`, `--annotated`. Keeps the headless 12-notebook check zero-error / zero-stderr.
8. **Atomic writes only.** Every per-signal CSV, `combined.csv`, `metadata.json`, `events.csv`, and `participants.csv` is written via `.tmp` + `os.replace`.

## Notebook cell layout

| #  | Cell ID                  | Purpose                                                                |
|----|--------------------------|------------------------------------------------------------------------|
| 1  | `code-setup`             | Imports + RUNS_ROOT                                                    |
| 2  | `code-constants`         | `SIGNAL_SPECS`, `EMOTION_COLORS`, `EMOTION_PROFILES`, demog targets    |
| 3  | `code-menu`              | ipywidgets researcher UI (n_users / duration / events / annotated)     |
| 4  | `code-menu-fallback`     | Defaults (n_users=2, duration=240, annotated, seed=42) when headless   |
| 5  | `code-demog-resolve`     | Sample participants from demographic distributions                      |
| 6  | `code-events`            | Build emotion event schedule per user                                  |
| 7  | `code-signals`           | Generate per-emotion-conditioned traces (six modalities × n_users)      |
| 8  | `code-write`             | Atomic export per user + run-root events.csv + participants.csv         |
| 9  | `code-viz1` … `code-viz3`| 3D plotly waterfall preview (per-user multi-signal stack)               |
| 10 | `code-verify`            | Re-read run from disk, assert row counts + label balance               |

## Verification

No standalone `_test_m2_*.py` — M2 is validated by:

1. **Headless 12-notebook check** executes the notebook every run and asserts no errors / no unfiltered stderr.
2. **Every downstream e2e test** (`_test_m3_upload.py`, `_test_m4_split.py`, `_test_m5_eda.py`, …) clones a real M2-produced run (`RUN-20260421-091948-0001`) into a fixture as the first step, so the M2 contract is implicitly checked on every regression run.

## Out of scope

- **Hyperrealistic physiology.** ECG morphology, HRV asymmetry, full PSD spectral shape — M2 uses simplified models for speed. Real-data calibration deferred.
- **Real-device acquisition.** Empatica E4 / EmbracePlus streaming is M11.
- **Adversarial / corner-case generators.** M6's e2e test injects synthetic corruption itself — M2 does not need to emit "broken" runs.
