# Plan: Module 2B — Data Annotation

## Context

We have new **live unannotated data from Empatica E4 wearables** recorded on autistic children. Separately, researchers have event logs (paper notes, video timestamps) recording when emotions/behaviours occurred — with start times, durations, and labels. We need a module to load the raw signals, let the researcher manually annotate events onto the data, validate the annotations, and export in the exact format downstream modules (M3-M8) expect. This module sits between M1/M2A (data acquisition) and M3 (data splitting) and is **optional** — skipped when data is already annotated (e.g., from simulation).

---

## File Structure

```
module_2b_annotation/
├── __init__.py              # Exports: ManualAnnotator, run_annotation
├── config.py                # Emotions, categories, colors, sampling rates, version
├── main.py                  # CLI menus + standalone entry + run_annotation() API
├── annotator.py             # ManualAnnotator class — core annotation engine
├── loader.py                # SignalLoader — load PipelinePacket or folder
├── validator.py             # AnnotationValidator — all validation rules
├── visualizer.py            # Static matplotlib plots with event overlays
├── exporter.py              # Write annotated CSVs + annotation files + metadata
└── requirements.txt         # No extra deps beyond pipeline baseline
```

**Output per run:**
```
outputs/M2B_v1.0.0_run_NNN/
  EDA.csv, BVP.csv, IBI.csv, ST.csv, ACC.csv   (with annotation columns)
  combined_signals.csv                           (with annotation columns)
  annotations_events.csv                         (event-level metadata)
  annotations_sample_labels.csv                  (per-sample at 64 Hz)
  signal_overview.png                            (pre-annotation signal plots)
  signal_annotated.png                           (post-annotation with event shading)
  packet_metadata.json                           (is_annotated=True)
```

---

## Implementation Steps

### Step 1: `config.py`
Self-contained constants (copied from M2A to avoid path collision per `_CONFLICTING_MODULES` pattern):
- `MODULE_VERSION = "1.0.0"`, `MODULE_LABEL = "M2B"`
- `EMOTIONS_ALL` — 13 valid labels: Happy, Anger, Fear, Disgust, Sad, Surprise, Hunger, Thirst, Toilet, Tired, SIB, ATO, GAB
- `CATEGORY_MAP` — emotion → category ("affective" / "physiological_need" / "behavioural")
- `EMOTION_METADATA` — per-emotion: color hex, valence, arousal, description (from M2A `EMOTION_PROFILES`)
- `SAMPLING_RATES` — {EDA:4, BVP:64, ST:4, ACC_X:32, ...}
- Validation thresholds: `MIN_EVENT_DURATION_S=3.0`, `MIN_ANNOTATION_DENSITY=0.05`
- `BATCH_CSV_REQUIRED_COLS = ["start_s", "emotion"]`

### Step 2: `loader.py` — SignalLoader
- `load(source)` → accepts PipelinePacket (in-memory) OR folder path string
- Folder loading: reads EDA.csv, BVP.csv, IBI.csv, ST.csv, ACC.csv + combined_signals.csv using `PipelinePacket.load()` via `_isolated_import(M1_DIR)`
- Detects `is_annotated` state; if already annotated, offers re-annotation (strips `target_label`, `event_id`, `category` columns) or load existing events for editing
- Returns `(packet, duration_s, existing_events_or_None, warnings)`

### Step 3: `validator.py` — AnnotationValidator
- `ValidationResult` dataclass: `is_valid`, `errors: list[str]`, `warnings: list[str]`
- `validate_event(event, all_events, duration_s)` — single event check
- `validate_all(events, duration_s)` — full set validation
- `validate_batch_csv(df)` — batch CSV schema check
- **Error rules:** invalid emotion, start<0, end>duration, end<=start, duration<3s, overlapping events
- **Warning rules:** density<5%, duration<10s, near recording boundary (<2s), single emotion class

### Step 4: `annotator.py` — ManualAnnotator
- `AnnotationEvent` dataclass: `event_id`, `emotion`, `start_s`, `duration_s` + computed `end_s`, `category`, `color`
- Core methods:
  - `add_event(emotion, start_s, duration_s)` → validates then appends
  - `edit_event(event_id, **kwargs)` → modify existing event
  - `delete_event(event_id)` → remove + renumber IDs
  - `import_from_csv(path)` → batch import from researcher's CSV
  - `clear_all_events()` → start over
  - `summary_table()` → terminal-printable table of all events
  - `apply_to_packet()` → add `target_label`, `event_id`, `category` columns to all signal DataFrames + combined, set `is_annotated=True`
- Label application uses vectorised numpy approach (same as M2A exporter): init arrays to "baseline"/0/"baseline", then mask per event

### Step 5: `visualizer.py` — AnnotationVisualizer
- `plot_overview(packet, output_path)` — raw signals for inspection before annotation (GridSpec layout, one panel per signal)
- `plot_annotated(packet, events, output_path)` — signals with colored event spans (timeline bar at top + `axvspan` fills per signal panel)
- Replicates M2A's `_draw_timeline_bar()` and `_shade_events_on_signal()` logic locally
- Uses Agg backend (static figures, consistent with rest of pipeline)

### Step 6: `exporter.py` — AnnotationExporter
- `export_all(packet, annotator, output_dir)` → writes all output files
- Signal CSVs: each signal DataFrame with annotation columns appended
- `annotations_events.csv`: matches M2A schema (event_id, emotion, category, valence, arousal, start_s, end_s, duration_s, color_hex, description)
- `annotations_sample_labels.csv`: time_s, label, event_id, category at 64 Hz
- `packet_metadata.json`: updated with is_annotated=True, n_events, unique_labels, module version
- Auto-numbered output folder: `M2B_v1.0.0_run_NNN/`

### Step 7: `main.py` — CLI + Pipeline API
**Interactive annotation workflow:**
1. Load data (PipelinePacket or folder path)
2. Generate overview plot → print path for researcher to inspect
3. Choose input method:
   - **Option 1:** Enter events one-by-one (CLI prompts: start_s, duration_s, emotion from numbered list)
   - **Option 2:** Import batch CSV (researcher's pre-prepared event log)
   - **Option 3:** Load existing annotations for editing (re-annotation path)
   - **Option 4:** Skip annotation
4. Review loop: list events → edit/delete/add more
5. Validate → show errors/warnings
6. Generate annotated plot → researcher confirms visually
7. Export all outputs

**Public API:**
```python
def run_annotation(packet, output_dir, interactive=True, batch_csv=None) -> PipelinePacket
```
- `interactive=True`: full CLI workflow
- `interactive=False, batch_csv=path`: non-interactive batch mode for automated pipeline

### Step 8: `__init__.py`
Export `ManualAnnotator` and `run_annotation`.

### Step 9: Integration into `run_pipeline_auto.py`
- Add `M2B_DIR = REPO_ROOT / "module_2b_annotation"` (line ~69)
- Add to `_CONFLICTING_MODULES`: `"loader"`, `"validator"` (line ~72)
- Add to `_detect_modules()`: `("M2B", "Data Annotation (optional)", M2B_DIR, "annotator.py")`
- Add runner function `run_m2b_annotation(packet, output_dir, batch_csv=None)`
- Insert pipeline step after M1/M2A, before M3:
  - Guard: `if "M2B" in available and not pkt.is_annotated`
  - Graceful failure: try/except, skip on error, continue pipeline
- Add `"M2B"` to `_STOP_ORDER` between `"M1"` and `"M3"`

---

## Batch CSV Format (researcher's event log)

Researchers provide a simple CSV:
```csv
start_s,duration_s,emotion
45.0,30.0,Fear
120.0,25.0,Happy
200.0,40.0,Anger
```
- Required columns: `start_s`, `emotion`
- Optional: `duration_s` OR `end_s` (if neither, user prompted for default duration)
- `emotion` is case-normalised (title-case) before validation

---

## Key Design Decisions

1. **Self-contained config** — all M2A constants replicated locally to maintain path isolation
2. **`AnnotationEvent` not `EventConfig`** — simpler dataclass without M2A signal model fields, but duck-types the same attributes for visualizer compatibility
3. **Re-annotation support** — can load previously annotated data, strip old labels, and re-annotate
4. **Validation-first** — all events validated before export; blocking errors must be fixed
5. **Optional in pipeline** — `if not pkt.is_annotated` guard means it's a no-op for simulated data

---

## Files to Modify

| File | Change |
|------|--------|
| `run_pipeline_auto.py` | Add M2B_DIR, detection, runner, pipeline step |
| `CLAUDE.md` | Add Module 2B documentation section |

## Files to Create

| File | Purpose |
|------|---------|
| `module_2b_annotation/__init__.py` | Public API |
| `module_2b_annotation/config.py` | Constants |
| `module_2b_annotation/main.py` | CLI + run_annotation() |
| `module_2b_annotation/annotator.py` | ManualAnnotator + AnnotationEvent |
| `module_2b_annotation/loader.py` | SignalLoader |
| `module_2b_annotation/validator.py` | AnnotationValidator |
| `module_2b_annotation/visualizer.py` | Overview + annotated plots |
| `module_2b_annotation/exporter.py` | All output files |
| `module_2b_annotation/requirements.txt` | Dependencies |

---

## Verification

1. **Standalone test:** Run `python module_2b_annotation/main.py`, point to an M2A output folder, enter 3 events via CLI, verify output CSVs have correct annotation columns
2. **Batch CSV test:** Prepare a 5-event CSV, import via batch mode, verify all events appear in output
3. **Re-annotation test:** Load already-annotated data, strip labels, re-annotate, verify new labels replace old
4. **Pipeline integration test:** Run `python run_pipeline_auto.py` — M2B should be detected and auto-skipped (simulated data is already annotated)
5. **Validation test:** Try adding overlapping events, invalid emotions, events beyond recording duration — all should be rejected with clear error messages
6. **Output format test:** Feed M2B output folder into M3 (data splitting) and verify it processes without errors
