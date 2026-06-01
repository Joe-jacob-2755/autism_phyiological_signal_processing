# Researcher Agent — Usage

`backend/notebooks/_research_agent.py` is the end-to-end pipeline driver. One invocation generates a fresh `RUN-*`, executes every M-notebook (M1 → M10) in series at researcher scale, records per-cell + per-notebook wall times, and collates the EDA / feature / model / XAI deliverables into one navigable HTML report.

It is **not** a replacement for the per-module e2e tests (`_test_m*_*.py`) — those are the fast-feedback path. The researcher agent is the slow-feedback "everything together at scale" path, intended to be run overnight or while away from the desk.

## How to invoke

```bash
# Researcher scale (27 users x 7200 s annotated; 1.5–4 h wall time)
cd backend
py -3 -X utf8 notebooks/_research_agent.py

# Thin plumbing check (5 users x 240 s; ~10 min wall time)
# Use this first to confirm the pipeline is alive before committing to a long run.
RESEARCH_THIN=1 py -3 -X utf8 notebooks/_research_agent.py
```

The script is fully self-contained — it reads no inputs from disk; M2 is the data source. Every invocation regenerates a brand-new `RUN-*` (deterministic via `SEED=42`).

## What it does

| Step | Notebook                            | Researcher-scale override                                                                 |
|------|-------------------------------------|--------------------------------------------------------------------------------------------|
| 1    | `01_M1_basics.ipynb`                | Read-only viewer; no override (M1 has no `code-menu` cell).                                |
| 2    | `02_M2_signal_generation.ipynb`     | `M2_N_USERS=27`, `M2_DURATION_S=7200`, `M2_EVENTS_PER_USER=12`, `M2_ANNOTATED=True`.       |
| 3    | `03_M3_annotation.ipynb`            | `M3_MODE="load_by_run_id"`, `M3_RUN_ID=<fresh>`. No new annotations — verifies plumbing.   |
| 4    | `04_M4_data_splitting.ipynb`        | Ratios `(20/27, 2/27, 5/27)` → 20 train / 2 val / 5 test.                                  |
| 5    | `05_M5_eda.ipynb`                   | `M5_ENABLE_TSNE=True`. Full EDA report.                                                    |
| 6    | `06_M6_preprocessing.ipynb`         | `M6_HAMPEL=True`, `M6_MOTION_G=0.05`. Default thresholds.                                  |
| 7    | `07_M7_features.ipynb`              | Both `[15, 30]` s windows; `M7_TOP_K=40`; researcher-scale RF importance.                  |
| 8    | `08_M8a_classification.ipynb`       | Full family zoo (8); both windows; FLF + DLF + per-modality baselines; HPO 10 / CV 3.      |
| 9    | `08_M8b_sequence.ipynb`             | BiLSTM + GRU; both windows; `M8B_EPOCHS=10`, `M8B_PATIENCE=3`.                             |
| 10   | `09_M9_evaluation.ipynb`            | `M9_PIPELINE_REPLAY=True`; `M9_DEMOGRAPHICS_AUDIT=True`.                                   |
| 11   | `09b_M9b_confidence.ipynb`          | `M9B_TOP_K=3`; `M9B_FIT_CALIBRATOR=True`.                                                  |
| 12   | `10_M10_xai.ipynb`                  | `M10_TOP_K=1`; `M10_N_BACKGROUND=100`; `M10_IG_N_STEPS=50`.                                |

## Where the outputs land

Every artefact lives under one fresh `RUN-*`:

```
data/runs/RUN-YYYYMMDD-HHMMSS-NNNN/
  events.csv  participants.csv  user_001/ ... user_027/
  splits/SPLIT-*/                    # M4
  eda/EDA-*/                         # M5
  user_*/preprocessed/               # M6
  user_*/features/FE-*/              # M7
  models/M8A-*/  models/M8B-*/       # M8a / M8b
  eval/M9-*/                         # M9
  confidence/M9B-*/                  # M9b
  xai/M10-*/                         # M10
  research/REPORT-YYYYMMDD-HHMMSS-NNNN/
    manifest.json                    # source_tag="research_v1", n_users, duration_s, seed,
                                     #   started_at, finished_at, total_elapsed_s, packages, host
    summary.html                     # primary deliverable: navigable index
    timings.csv                      # one row per (notebook, cell): nb, cell_idx, cell_id, duration_s, status
    timings_per_notebook.csv         # one row per notebook: nb, n_cells, duration_s, status, started_at
    links.json                       # dual-key {machine, display} for every collated artefact
    notebook_outputs/                # per-notebook captured stdout/stderr (truncated to 100 KB)
      01_M1_basics.txt  02_M2_signal_generation.txt  ...  10_M10_xai.txt
```

## How to read `summary.html`

Open `summary.html` in a browser (works in VS Code's preview too).

- **Header banner** — total elapsed time, fresh `RUN-*` ID, `n_users`, `duration_s`, package versions.
- **Per-notebook timings table** — 12 rows; status (`ok`/`failed`), wall time, cell count.
- **Slowest 15 cells** — sorted descending by `duration_s`. First place to look when optimising.
- **Collated artefacts** — anchor links to the EDA report, every per-user feature report, M8a/M8b/M9/M9b/M10 reports. All `<a href>` links — relative paths into the same run, no copies. One source of truth.

For deeper analysis, load `timings.csv` into pandas:

```python
import pandas as pd
df = pd.read_csv("data/runs/RUN-*/research/REPORT-*/timings.csv")
df.groupby("nb")["duration_s"].sum().sort_values(ascending=False)
```

## Failure semantics

The researcher agent runs with `allow_errors=False`. If any cell raises, the script:

1. Captures the failing cell index + traceback.
2. Writes a partial `timings.csv` covering every notebook that completed.
3. Writes a partial `manifest.json` with `status="failed"` and `failed_at=<notebook>`.
4. Exits with code `1` and prints the failing-cell traceback to stderr.

A researcher discovering a regression at hour 3 wants to know now, not after another 4 hours. There is no auto-retry.

## Determinism

`SEED=42` everywhere; M4 uses ratio-based deterministic shuffle. Two invocations with the same Python / numpy / pandas / sklearn / torch versions yield bit-identical row counts, identical model architectures, and identical feature counts. Wall-clock timings naturally differ.

## GPU / NPU acceleration (per platform)

The notebooks auto-detect the best available compute backend at runtime: **CUDA → DirectML → CPU** for PyTorch (M8b training, M9/M9b/M10 sequence inference); **CUDAExecutionProvider → DmlExecutionProvider → CPUExecutionProvider** for ONNX Runtime (M8a/M8b ONNX equivalence checks + latency benches). XGBoost in M8a auto-routes to CUDA when available; sklearn families auto-patch with Intel oneAPI fast paths if `scikit-learn-intelex` is installed.

No code changes are required to switch boxes. Just install the right packages on each:

| Box                                  | Install                                                                              | What gets accelerated                                                              |
|--------------------------------------|--------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| **NVIDIA (CUDA)**                    | `pip install torch --index-url https://download.pytorch.org/whl/cu121` (match CUDA version). XGBoost CUDA support ships in the default wheel. | M8b training (10–20×), M9/M9b/M10 sequence inference, XGBoost in M8a, ONNX runtime via CUDAExecutionProvider. |
| **NVIDIA (full sklearn GPU)**        | Above + `pip install cuml-cu12` (optional)                                            | RandomForest / LogReg / SVC / KMeans in M8a (5–15× over CPU sklearn).              |
| **Intel CPU**                        | `pip install scikit-learn-intelex`                                                    | M8a sklearn families (2–4× via oneAPI fast paths).                                 |
| **Intel iGPU / Arc, Adreno (Snapdragon)** | `pip install torch-directml onnxruntime-directml`<br>(torch-directml currently has wheels for Python ≤ 3.13; onnxruntime-directml has cp314) | M8b training + M9/M9b/M10 inference via DirectML, ONNX runtime via DmlExecutionProvider. |
| **CPU only (any platform)**          | No install needed.                                                                    | The pipeline runs cleanly on CPU; M8b auto-reduces its HPO grid (1 arch / 1 window / 1 hparam point / 5 epochs) so the researcher agent doesn't time out at 8 h. |

### ONNX export prerequisites

For M8a / M8b ONNX export to succeed (so `equiv_check` and `bench_latency` can exercise the EP path on real artefacts):

```bash
pip install onnxscript            # required by torch.onnx.export 2.9+ (M8b)
pip install onnxconverter-common  # required by onnxmltools for XGBoost (M8a)
```

Without these:
- M8a sklearn families still export via `skl2onnx` (we unwrap `imblearn.Pipeline` automatically).
- M8a's XGBoost export `skipped` with `onnxconverter_common missing`.
- M8b export `skipped` with `onnxscript missing` — `equiv_check` and `bench_latency` will record `skipped`.

The pipeline still trains and scores cleanly without ONNX export; only the EP-on-Adreno benchmark path is gated on these deps.

### Override env vars

- `TORCH_DEVICE_OVERRIDE=cpu` — force PyTorch to CPU even when CUDA/DML is present (numerics debug).
- `ORT_EP_OVERRIDE=cpu` — force ONNX Runtime to CPU EP only.
- `SKLEARN_INTELEX=0` — disable the Intel sklearn patch even when `sklearnex` is installed.

### Verification

After installing per-platform packages, run any one notebook (e.g. `08_M8b_sequence.ipynb`) and check the device print at the top of `code-helpers-device`:

```
M8b: torch device  = cuda             # or cuda:0, dml(0), cpu
M8b: ORT providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
```

If the print shows `cpu` despite installing the GPU package, the wheel didn't match your Python version — check `pip install --dry-run` first.

## When NOT to use this

- **CI / per-PR checks** — use the headless 12-notebook check in [`CLAUDE.md`](../CLAUDE.md) and the per-module `_test_m*_*.py` scripts. Those run in seconds-to-minutes.
- **Debugging a single module** — use that module's `_test_<module>*.py`. The researcher agent is intentionally slow.
- **Generating M2 data only** — open `02_M2_signal_generation.ipynb` and click Run All. The researcher agent's M2 step is one of twelve, not the headline.

## See also

- [`backend/notebooks/_research_agent.py`](../backend/notebooks/_research_agent.py) — implementation
- [`backend/notebooks/ERROR_LOG.md`](../backend/notebooks/ERROR_LOG.md) — last successful run timestamp + headless-check status
- [`CLAUDE.md`](../CLAUDE.md) — overall V3 architecture, headless 12-notebook check, common commands
