# CLAUDE.md — Autistic Children: Behavioural Analysis and Prediction (V2)

This file is the single source of truth for AI-assisted development on this codebase. Read it before writing, modifying, or reviewing any code.

---

## Project Overview

**Goal:** End-to-end AI pipeline to predict **emotions and behaviours in autistic children** from physiological signals collected by wrist-worn wearables (Empatica E4 and equivalents).

**Clinical motivation:** Non-verbal and minimally verbal autistic children often cannot verbally communicate internal states — fear, pain, hunger, distress. This pipeline gives caregivers and clinicians a continuous, objective, non-invasive window into those states.

**Version:** V2 — a complete rewrite.

Compared with V1, V2:
- Uses proper Python packaging (no `sys.path` manipulation).
- Separates **Data Acquisition (M1)** from **Signal Generation (M2)**. M1 is a pure ingress layer; M2 is the synthetic-signal engine M1 invokes when the acquisition source is "simulated".
- Pydantic models for every config and data contract.
- Dual interface on every module: Typer CLI + FastAPI endpoints, backed by the same Python functions.
- Structured JSON logging via `structlog`.
- Co-located tests per module.
- React/Next.js frontend replaces Streamlit.

---

## Technology Stack

| Layer              | Technology                         | Version  |
|--------------------|------------------------------------|----------|
| Backend runtime    | Python                             | >= 3.11  |
| Web framework      | FastAPI                            | >= 0.104 |
| Validation/config  | Pydantic + pydantic-settings       | >= 2.5   |
| CLI                | Typer + Rich                       | >= 0.9   |
| Logging            | structlog                          | >= 23.2  |
| Data processing    | numpy, scipy, pandas               | >= 1.26, >= 1.11, >= 2.1 |
| ML                 | scikit-learn (PyTorch later)       | >= 1.3   |
| Frontend framework | Next.js (React)                    | 14+      |
| Frontend language  | TypeScript                         | 5+       |
| Frontend styling   | Tailwind CSS                       | 3+       |
| Backend testing    | pytest + pytest-asyncio            | >= 7.4   |
| Frontend testing   | Jest + React Testing Library       | latest   |

---

## Repository Structure

```
Autistic Children_Behavioural Analysis and Prediction/
├── CLAUDE.md                              # This file
├── README.md                              # Project overview
├── pyproject.toml                         # Root config (pytest, ruff)
├── .gitignore
├── .env.example
│
├── backend/
│   ├── pyproject.toml                     # Backend dependencies
│   ├── conftest.py                        # Shared pytest fixtures
│   ├── cli.py                             # Root Typer app — mounts per-module CLIs
│   │
│   ├── core/                              # Shared infrastructure (cross-module)
│   │   ├── constants.py                   # Signal specs, emotion profiles, demographics
│   │   ├── demographics.py                # Participant profile generation
│   │   ├── exceptions.py                  # Custom exception hierarchy
│   │   ├── logging_setup.py               # structlog JSON logging
│   │   ├── output_manager.py              # Auto-numbered run folders
│   │   ├── pipeline_packet.py             # V2 data contract (Pydantic)
│   │   └── validators.py                  # Signal range + DataFrame validation
│   │
│   ├── m1_data_acquisition/               # Module 1: Data Acquisition (ingress only)
│   │   ├── config.py
│   │   ├── router.py                      # FastAPI endpoints
│   │   ├── schemas.py                     # Request/response models
│   │   ├── cli.py                         # Typer commands
│   │   ├── modes/
│   │   │   ├── create_from_source.py      # Mode 1: dispatch to generator (M2) or external source
│   │   │   ├── import_dataset.py          # Mode 2: import from previous run or filesystem
│   │   │   └── live_feed.py               # Mode 3: live stream (device or replay)
│   │   └── tests/
│   │
│   ├── m2_signal_generation/              # Module 2: Synthetic Signal Generation
│   │   ├── config.py                      # SimulationConfig (Pydantic)
│   │   ├── router.py
│   │   ├── schemas.py
│   │   ├── cli.py
│   │   ├── generators/
│   │   │   ├── event_scheduler.py         # Emotion/event placement over timeline
│   │   │   ├── signal_generators.py       # EDA, BVP, IBI, ST, ACC waveforms
│   │   │   ├── noise_injector.py          # Realistic noise profiles
│   │   │   ├── auto_annotator.py          # Labels + SQI
│   │   │   └── user_profile_generator.py  # Per-user physiology + demographics
│   │   ├── simulator.py                   # 6-step orchestrator
│   │   ├── exporter.py                    # CSV/JSON export helpers
│   │   └── tests/
│   │
│   ├── api/                               # FastAPI application
│   │   ├── app.py                         # App factory + router mounting
│   │   ├── middleware.py                  # CORS, request logging
│   │   └── dependencies.py
│   │
│   └── agents/                            # Review/testing agent definitions
│
├── frontend/                              # Next.js application
│   └── src/
│       ├── app/                           # App Router pages
│       ├── components/
│       └── lib/                           # API client, types, constants
│
├── docs/                                  # Documentation
└── data/                                  # gitignored
    ├── runs/                              # Auto-numbered pipeline outputs
    └── imports/                           # User-uploaded datasets
```

---

## Critical Architecture Rules

### 1. No `sys.path` manipulation
Every module is a proper Python package under `backend/`. Import with absolute paths:

```python
# CORRECT
from core.constants import EMOTION_PROFILES
from m2_signal_generation.config import SimulationConfig

# WRONG
sys.path.insert(0, str(M1_DIR))
from config import EMOTION_PROFILES  # which config.py??
```

### 2. `PipelinePacket` is the only inter-module data contract

Defined in `core/pipeline_packet.py` as a Pydantic model:

```python
from core.pipeline_packet import PipelinePacket, SourceType

packet = PipelinePacket(
    signals={"EDA": eda_df, "BVP": bvp_df, ...},
    combined=combined_df,           # All channels resampled to 64 Hz
    metadata={"user_id": "user_001", ...},
    source_type=SourceType.SIMULATED,
    is_annotated=True,
    session_id="SES-user_001",
    user_id="user_001",
)
```

**Routing rule:**
- `is_annotated = True`  → training / testing path
- `is_annotated = False` → deployment / inference path

### 3. M1 produces packets, M2 produces packets M1 wraps

- **M2 is a service, not a pipeline entry point for end users.** M2 can be exercised standalone via its own CLI/API (useful for debugging the generator), but in a real run it is invoked *by M1* when `source = simulated`.
- M1 is always the canonical ingress. Every `PipelinePacket` entering M3+ has an M1 provenance stamp (`source_type`, `acquired_at`, `run_id`), regardless of whether the bytes came from M2, a file import, or a live device.
- This means downstream modules never branch on "simulated vs real" — they receive packets from M1 and trust the packet contract.

### 4. Config injection via Pydantic
All configuration is Pydantic models passed as constructor arguments. No global config imports:

```python
# CORRECT
class SignalSimulator:
    def __init__(self, config: SimulationConfig):
        self.config = config

# WRONG
from config import NOISE_LEVEL
```

### 5. Auto-numbered output folders
Every run creates `data/runs/RUN-YYYYMMDD-HHMMSS-XXXX/`. Never overwrite.

### 6. NumPy 2.x compatibility
- `np.trapezoid()` not `np.trapz()`.
- `arr.max() - arr.min()` not `arr.ptp()`.

### 7. Dual interface: CLI + Web
Every module operation is reachable via both Typer CLI and FastAPI endpoint. Both call the same underlying Python functions — never duplicate logic between them.

---

## Physiological Signals

All modules operate on five wearable modalities from Empatica E4 / equivalent:

| Signal        | Full Name                  | Sample Rate  | Unit | Range         |
|---------------|----------------------------|--------------|------|---------------|
| EDA           | Electrodermal Activity     | 4 Hz         | uS   | 0.01–30.0     |
| BVP           | Blood Volume Pulse (PPG)   | 64 Hz        | nT   | -300 to +300  |
| IBI           | Inter-Beat Interval        | Event-based  | ms   | 300–1500      |
| ST            | Skin Temperature           | 4 Hz         | °C   | 25.0–40.0     |
| ACC_X/Y/Z     | 3-Axis Accelerometer       | 32 Hz        | g    | -4.0 to +4.0  |

**Canonical CSV column names:**
`timestamp_s`, `EDA_uS`, `BVP_nT`, `IBI_ms`, `ST_degC`, `ACC_X_g`, `ACC_Y_g`, `ACC_Z_g`, `target_label`, `event_id`, `category`.

---

## Target States (10 + 3)

### Affective Emotions (6)
`Happy`, `Anger`, `Fear`, `Disgust`, `Sad`, `Surprise`

### Physiological Need States (4)
`Hunger`, `Thirst`, `Toilet`, `Tired`

### Behavioural States (3)
`SIB` (Self-Injurious Behaviour), `ATO` (Aggression Towards Others), `GAB` (General Agitated Behaviour)

---

## Participant Demographics

| Field              | Values                                    | Distribution                |
|--------------------|-------------------------------------------|-----------------------------|
| `age`              | 5–15 years                                | Uniform                     |
| `gender`           | Male / Female / Non-binary                | 75% / 22% / 3%              |
| `ethnicity`        | 5 categories                              | UK population-weighted      |
| `autism_severity`  | Low / Medium / Severe                     | DSM-5 Level 1/2/3           |
| `verbal_status`    | Verbal / Minimally verbal / Non-verbal    | 55% / 25% / 20%             |
| `comorbidity`      | Yes / No                                  | 70% / 30%                   |

**Severity → reactivity multiplier on EDA/HR:** `Low=1.0x`, `Medium=1.3x`, `Severe=1.6x`.

---

## Module Reference

Every module exposes a Typer CLI subcommand under the root `pipeline` app and a FastAPI router mounted under `/api/v1/<module>`.

---

### Module 1 — Data Acquisition (ingress only)

**Purpose:** Single entry point for any data flowing into the pipeline. M1 itself **does not generate signals** — for simulated data it delegates to M2. M1 is responsible for: selecting the source, producing `PipelinePacket`s, stamping provenance, and writing outputs to an auto-numbered run folder.

**Acquisition modes:**

| Mode        | Source                  | `is_annotated`        | Notes                                           |
|-------------|-------------------------|-----------------------|-------------------------------------------------|
| `create`    | `simulated`             | user-specified        | Delegates to M2 with a `SimulationConfig`       |
| `create`    | `device` (future)       | False                 | Pull from physical E4 / equivalent              |
| `import`    | previous run id         | detected from files   | Load from `data/runs/<run_id>/`                 |
| `import`    | filesystem path         | detected from files   | Load from user-selected folder                  |
| `live`      | device stream           | False (default)       | Real-time ingest, optional live annotation      |
| `live`      | replay of run           | inherits from run     | Stream a stored run at wall-clock pace          |

**CLI:**
```bash
# Create via simulated source (M1 invokes M2 internally)
pipeline m1 create --source simulated --annotated --n-users 5 --duration 240 --seed 42
pipeline m1 create --source simulated --no-annotated --n-users 2

# Import
pipeline m1 import-run RUN-20260420-101500-0001
pipeline m1 import-path /path/to/dataset

# Live
pipeline m1 live --source device --duration 300 --no-annotated
pipeline m1 live --source replay --run-id RUN-20260420-101500-0001

# Utility
pipeline m1 list-runs
pipeline m1 health
```

**Option reference (flags common across subcommands):**
| Flag             | Type               | Default            | Applies to            |
|------------------|--------------------|--------------------|-----------------------|
| `--source`       | `simulated/device/replay` | —           | `create`, `live`      |
| `--annotated / --no-annotated` | bool | `--no-annotated`  | `create`, `live`      |
| `--n-users`      | int                | 2                  | `create`              |
| `--duration`     | int (seconds)      | 240                | `create`, `live`      |
| `--seed`         | int                | 42                 | `create`              |
| `--run-id`       | str                | —                  | `import-run`, `live --source replay` |
| `--path`         | Path               | —                  | `import-path`         |
| `--output-dir`   | Path               | `data/runs`        | all                   |

**API endpoints:**
| Method | Path                                  | Purpose                          |
|--------|---------------------------------------|----------------------------------|
| POST   | `/api/v1/m1/create`                   | Create via source (delegates to M2 if simulated) |
| GET    | `/api/v1/m1/runs`                     | List previous runs               |
| POST   | `/api/v1/m1/import/run`               | Import from previous run         |
| POST   | `/api/v1/m1/import/filesystem`        | Import from filesystem path      |
| POST   | `/api/v1/m1/live/start`               | Start live feed                  |
| POST   | `/api/v1/m1/live/stop`                | Stop live feed                   |
| GET    | `/api/v1/m1/health`                   | Health check                     |

**Output:** Per-signal CSVs, combined CSV (64 Hz), `metadata.json`, written to `data/runs/<run_id>/user_<NNN>/`.

**Connection to next module:** Emits `List[PipelinePacket]` in-memory plus `run_id` on disk. M3 (Annotation) accepts either.

---

### Module 2 — Signal Generation (synthetic source)

**Purpose:** The synthetic physiological-signal engine. Produces realistic EDA / BVP / IBI / ST / ACC traces with optional per-event emotion labels. Normally invoked **by M1**, but exposed standalone for debugging and dataset-design experimentation.

**Pipeline (6-step orchestrator in `simulator.py`):**
1. Resolve `SimulationConfig` + seeded RNG.
2. Generate per-user profile (demographics → reactivity multipliers).
3. Schedule events across the session timeline.
4. Generate baseline signals.
5. Inject event-conditioned responses + noise.
6. Auto-annotate (labels, SQI) and return packet(s).

**CLI:**
```bash
# Generate a dataset standalone (writes packets to disk like M1)
pipeline m2 generate --annotated --n-users 5 --duration 240 --seed 42
pipeline m2 generate --no-annotated --n-users 2 --duration 120

# Preview a single emotion trace (fast, no disk write unless --save)
pipeline m2 preview --emotion Happy --duration 30 --save ./preview.csv
pipeline m2 preview --emotion Anger --duration 15

# Introspection
pipeline m2 list-emotions
pipeline m2 list-profiles
pipeline m2 describe-config          # Print resolved SimulationConfig as JSON
```

**Option reference:**
| Flag                  | Type                  | Default  | Applies to   |
|-----------------------|-----------------------|----------|--------------|
| `--annotated / --no-annotated` | bool          | `--annotated` | `generate` |
| `--n-users`           | int                   | 2        | `generate`   |
| `--duration`          | int (seconds)         | 240      | `generate`, `preview` |
| `--seed`              | int                   | 42       | `generate`, `preview` |
| `--emotion`           | str (from list)       | —        | `preview`    |
| `--severity`          | `Low/Medium/Severe`   | random   | `generate`   |
| `--noise-profile`     | `clean/typical/noisy` | `typical`| `generate`, `preview` |
| `--events-per-user`   | int                   | 6        | `generate`   |
| `--save`              | Path                  | —        | `preview`    |
| `--output-dir`        | Path                  | `data/runs` | `generate` |

**API endpoints:**
| Method | Path                           | Purpose                                |
|--------|--------------------------------|----------------------------------------|
| POST   | `/api/v1/m2/generate`          | Generate a full dataset                |
| POST   | `/api/v1/m2/preview`           | Generate a short single-emotion trace  |
| GET    | `/api/v1/m2/emotions`          | List supported emotions                |
| GET    | `/api/v1/m2/profiles`          | List supported demographic profiles    |
| GET    | `/api/v1/m2/health`            | Health check                           |

**Output when run standalone:** same shape as M1 output (`data/runs/<run_id>/...`) so the results are interchangeable.

**Contract:** Returns `List[PipelinePacket]` with `source_type = SourceType.SIMULATED`.

---

### Planned Modules (stubs — to be implemented)

Command surfaces below are the target CLI/API shape. Implement these one at a time; update this file when behaviour changes.

#### M3 — Annotation
```bash
pipeline m3 annotate --run-id <id> --mode manual      # Launches review UI
pipeline m3 annotate --run-id <id> --mode batch --rules ./rules.yaml
pipeline m3 export --run-id <id> --format parquet
```

#### M4 — Data Splitting
```bash
pipeline m4 split --run-id <id> --by user --ratios 70:15:15 --seed 42
pipeline m4 split --run-id <id> --by session --stratify severity
pipeline m4 describe --split-id <id>
```

#### M5 — Exploratory Data Analysis
```bash
pipeline m5 report --run-id <id> --format html
pipeline m5 distributions --run-id <id> --signal EDA
pipeline m5 per-demographic --run-id <id> --field autism_severity
```

#### M6 — Preprocessing
```bash
pipeline m6 preprocess --run-id <id> --pipeline default
pipeline m6 preprocess --run-id <id> --filter-eda butter:2:0.05-1.0 --resample 64
pipeline m6 list-pipelines
```

#### M7 — Feature Engineering
```bash
pipeline m7 extract --run-id <id> --window 30 --stride 5 --feature-set core
pipeline m7 list-features
pipeline m7 select --run-id <id> --method mrmr --k 50
```

#### M8 — Model Training
```bash
pipeline m8 train --split-id <id> --model rf --target emotion
pipeline m8 train --split-id <id> --model xgboost --hparams ./hparams.yaml
pipeline m8 list-models
pipeline m8 resume --run-id <id>
```

#### M9 — Evaluation
```bash
pipeline m9 evaluate --model-id <id> --split test
pipeline m9 compare --model-ids a,b,c --metric macro_f1
pipeline m9 per-demographic --model-id <id> --field verbal_status
```

#### M10 — Real-Time Simulation
```bash
pipeline m10 simulate --model-id <id> --run-id <id> --speed 1.0
pipeline m10 simulate --model-id <id> --source device
pipeline m10 metrics --session-id <id>
```

#### M11 — Adaptive Learning
```bash
pipeline m11 adapt --model-id <id> --feedback ./labels.csv
pipeline m11 drift --model-id <id> --window 24h
pipeline m11 rollback --model-id <id> --to <checkpoint>
```

---

## Inter-Module Data Flow

```
                (simulated source)
                       │
               ┌───────▼───────┐
               │  M2 Signal    │   standalone CLI/API also available
               │  Generation   │   (debug / dataset-design)
               └───────┬───────┘
                       │ List[PipelinePacket]
                       ▼
┌──────────────────────────────────────────┐
│   M1 Data Acquisition  ◄── device / file │
│   (ingress, provenance, run_id stamping) │
└──────────────────────┬───────────────────┘
                       │ List[PipelinePacket] (+ run_id on disk)
                       ▼
          M3 Annotation ─► M4 Splitting ─► M5 EDA
                ─► M6 Preprocessing ─► M7 Features
                ─► M8 Training ─► M9 Evaluation
                ─► M10 Real-Time Sim ─► M11 Adaptive
```

Every arrow carries `PipelinePacket`s. `run_id` links outputs across modules.

---

## Development Guidelines

### Adding a New Module

1. Create `backend/mN_module_name/` with `__init__.py`, `config.py`, `router.py`, `schemas.py`, `cli.py`, `tests/`.
2. Config is a Pydantic `BaseModel` — no bare constants.
3. Router uses `APIRouter`, mounted in `api/app.py`.
4. CLI is a Typer app added under `backend/cli.py`.
5. Accept `PipelinePacket` or `run_id` as input.
6. Write outputs via `core.output_manager`.
7. Tests precede "done".
8. Update the Module Reference section in this file with the new module's CLI + API surface.

### Code Standards
- PEP 8, max line length 100.
- Type hints on all public functions.
- NumPy-style docstrings.
- All random operations must accept a seeded `np.random.Generator`.
- No magic numbers — constants live in `core/constants.py` or a module's `config.py`.
- Pydantic models for all structured data.

### Testing
```bash
pytest backend/ -v --tb=short                                # all tests
pytest backend/m1_data_acquisition/tests/ -v                 # M1 only
pytest backend/m2_signal_generation/tests/ -v                # M2 only
pytest backend/ --cov=backend --cov-report=html              # coverage
```

---

## Development Philosophy

### Seven Principles for Clinical AI Pipeline Development

1. **Every number has a provenance trail.** Traceable from raw sensor to prediction.
2. **Determinism is non-negotiable.** Same input + same seed → bit-identical output.
3. **Fail loudly on physiological implausibility.** Never clamp and continue silently.
4. **Defend the vulnerable population.** Validate per demographic subgroup.
5. **Separate what you know from what you infer.** Raw / cleaned / features / predictions are different categories.
6. **Code review must verify numerical correctness.** Check filter stability, boundary effects, NaN propagation.
7. **Design for the audit.** Structure outputs so a reviewer can understand without running code.

---

## Glossary

| Term              | Definition                                                        |
|-------------------|-------------------------------------------------------------------|
| EDA               | Electrodermal Activity — skin conductance                         |
| SCL               | Skin Conductance Level — tonic EDA component                      |
| SCR               | Skin Conductance Response — phasic EDA component                  |
| BVP               | Blood Volume Pulse — PPG signal                                   |
| IBI               | Inter-Beat Interval — ms between heartbeats                       |
| HRV               | Heart Rate Variability                                            |
| ST                | Skin Temperature — wrist peripheral                               |
| ACC               | Accelerometer — 3-axis wrist motion                               |
| SQI               | Signal Quality Index — 0–1 per window                             |
| PipelinePacket    | Pydantic model — standardised inter-module data contract          |
| ASD               | Autism Spectrum Disorder                                          |
| SIB               | Self-Injurious Behaviour                                          |
| ATO               | Aggression Towards Others                                         |
| GAB               | General Agitated Behaviour                                        |
| SMOTE             | Synthetic Minority Over-sampling Technique                        |
