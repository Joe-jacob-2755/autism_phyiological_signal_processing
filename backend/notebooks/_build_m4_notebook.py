"""One-shot builder for 04_M4_data_splitting.ipynb.

We build via nbformat (rather than NotebookEdit) because OneDrive + VS Code
can race on cell-level edits; nbformat writes the whole file in one rename.

Run:  python backend/notebooks/_build_m4_notebook.py

This script is removed after the notebook builds and runs cleanly headless.
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "04_M4_data_splitting.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 04 · M4 Data Splitting — global model + per-user personalisation

**What M4 produces.** Two families of train/val/test splits from one annotated run, one for each stage of training:

1. **Global (population) splits** — by-user partitioning: entire users go to train, val, or test. Measures how well a model generalises to **children it has never seen**.
2. **Per-user (personalisation) splits** — temporal within-user: first 60% of each user's timeline → train, next 20% → val, last 20% → test. Measures how well a model adapted to a specific user predicts **their future** from **their past**.

Each family produces a *multimodal* variant (all 6 signals at 64 Hz, from `combined.csv`) and six *unimodal* variants (one signal at native rate). That's 1 + 6 = 7 views in the global family, and 7 per user in the per-user family.

**Optional module.** M4 is optional for now. In early prototyping the run may have too few users for a meaningful by-user global split (we default to ≥5 users required). The researcher menu offers an explicit **Skip M4** button so you can run the rest of the pipeline without a split.

**What M4 does NOT do** (intentional — see scaffolds below):
- **No stratified splitting yet.** The current `strategy="random"` scaffolds a call site; future work fills in `strategy="stratified"` to balance emotion counts across train/val/test.
- **No windowing yet.** A `WindowConfig` scaffold and `apply_windowing()` stub mark where BiLSTM-style sliding-window segmentation drops in, producing `windows_train.npz` / `windows_val.npz` / `windows_test.npz` per view.

**Inputs.** Any annotated run — M2 annotated mode (labels in the raw per-user folder) or M3 (labels in `<user>/annotated/`). M4 prefers the M3 `annotated/` subfolder when present.

**Troubleshooting.** See [`ERROR_LOG.md`](ERROR_LOG.md)."""

# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Notebook-local paths (relative to backend/ which is the working dir when
# nbclient executes).
RUNS_ROOT = Path("data/runs")

# Canonical signal names shared with M1/M2/M3. Combined CSV is at 64 Hz;
# per-signal CSVs are at native sample rate.
SIGNAL_NAMES = ["EDA", "BVP", "IBI", "ST", "ACC", "RR"]

# Defaults — overridable from the researcher menu below.
DEFAULT_GLOBAL_RATIOS  = (0.60, 0.20, 0.20)   # train / val / test
DEFAULT_PER_USER_RATIOS = (0.60, 0.20, 0.20)
DEFAULT_SEED = 42

# Minimum eligible users for a by-user global split to be non-degenerate.
# 5 → 3/1/1 under 60/20/20. If you have fewer users, skip M4 or acquire more.
MIN_USERS_FOR_GLOBAL = 5

# Tag written into every split's manifest.json so downstream can detect the
# origin. Bump this if the split layout changes.
SPLIT_SOURCE_TAG = "m4_v1"
'''

# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## 1. Design — two splits, one pipeline

### Two stages, two axes

| Stage | Split axis | Purpose | Default ratios |
|-------|-----------|---------|----------------|
| **Global** | by-user | Generalisation to unseen children | 60/20/20 |
| **Per-user** | temporal within-user | Past-predicts-future on one child | 60/20/20 |

### Output layout

```
RUN-XXX/splits/SPLIT-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                   # ratios, seed, strategy, user→split assignment, windowing cfg
  global/
    multimodal/{train,val,test}.csv + manifest.json
    unimodal/EDA/{train,val,test}.csv + manifest.json
    unimodal/BVP/{train,val,test}.csv + manifest.json
    ...   (one folder per signal, 6 total)
  per_user/
    user_001/
      multimodal/{train,val,test}.csv + manifest.json
      unimodal/EDA/{train,val,test}.csv + manifest.json
      unimodal/BVP/...
    user_002/...
```

Column semantics on every train/val/test CSV are byte-identical to the source `combined.csv` / `<SIGNAL>.csv` — M4 only **partitions** rows. No transformation, no resampling, no feature extraction. That's M6/M7.

### Extension points — where to drop future code

Three clearly-named stubs in `code-helpers` mark the integration points:

1. **`split_users(strategy="stratified")`** — balance emotion distribution across train/val/test user buckets. Falls back to random for now.
2. **`temporal_slice(strategy="stratified")`** — cut each user's timeline on event boundaries so each split sees comparable event coverage. Falls back to linear row-slicing for now.
3. **`apply_windowing(cfg: WindowConfig)`** — sliding-window segmentation for BiLSTM / Transformer sequence models. Writes `windows_<phase>.npz` alongside each view's CSVs. No-op until filled in; the menu's "Advanced" accordion lets you dial in `window_s` / `stride_s` / `label_strategy` today so the manifest is ready when the stub is implemented.

Each scaffold emits a warning when called in its unfinished mode, so silent regressions are loud. Manifests always record the strategy and windowing config so future re-splits are traceable."""

# ───────────────────────────── 4. code-helpers ─────────────────────────
CODE_HELPERS = '''@dataclass
class WindowConfig:
    """Scaffold for BiLSTM-style sliding-window segmentation.

    When `enabled` is True, M4 would emit `windows_<phase>.npz` per view
    containing (X, y, t_start, event_ids). Currently the materialising
    function `apply_windowing` is a no-op that just records the config in
    the manifest.
    """
    enabled: bool = False
    window_s: float = 30.0
    stride_s: float = 5.0
    label_strategy: str = "majority"   # majority | first | last | sequence
    sample_rate_hz: int = 64           # 64 for combined; native for unimodal


def apply_windowing(df: pd.DataFrame, cfg: WindowConfig, out_path: Path) -> dict:
    """Sliding-window segmentation stub.

    TODO(BiLSTM): slide a window of length cfg.window_s at stride
    cfg.stride_s over df. For each window derive y via cfg.label_strategy
    (majority / first / last / sequence). Save to out_path:
        X:          np.ndarray (n_windows, W, n_signals)
        y:          np.ndarray (n_windows,) or (n_windows, W)
        t_start:    np.ndarray (n_windows,)
        event_ids:  np.ndarray (n_windows,)

    Currently a no-op: if cfg.enabled, records status='scaffolded' so the
    manifest downstream can detect that windowing was asked for but not
    yet produced.
    """
    if not cfg.enabled:
        return {"status": "disabled"}
    warnings.warn(
        "apply_windowing: scaffolded only — no .npz will be written. "
        "Fill in the stub to produce BiLSTM-ready windows.",
        UserWarning,
        stacklevel=2,
    )
    return {
        "status": "scaffolded",
        "config": asdict(cfg),
        "todo": "implement sliding-window segmentation",
    }


def _split_users_random(users: list[dict],
                        ratios: tuple[float, float, float],
                        rng: np.random.Generator) -> dict[str, list[str]]:
    """Deterministic random by-user split. Users are shuffled with `rng`,
    then sliced at ratio boundaries. Returns {'train': [...], 'val': [...],
    'test': [...]} of user_ids.
    """
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios must sum to 1.0, got {ratios} (sum={sum(ratios)})")
    n = len(users)
    idxs = np.arange(n)
    rng.shuffle(idxs)
    shuffled = [users[i]["user_id"] for i in idxs]
    n_train = int(round(ratios[0] * n))
    n_val   = int(round(ratios[1] * n))
    # test gets the rest so rounding never drops a user
    train = shuffled[:n_train]
    val   = shuffled[n_train:n_train + n_val]
    test  = shuffled[n_train + n_val:]
    if not (train and val and test):
        raise ValueError(
            f"degenerate by-user split: {len(train)}/{len(val)}/{len(test)} "
            f"from n={n} users at ratios {ratios}. Need more users."
        )
    return {"train": train, "val": val, "test": test}


def split_users(users: list[dict],
                ratios: tuple[float, float, float],
                rng: np.random.Generator,
                strategy: str = "random") -> dict[str, list[str]]:
    """By-user split for the global stage.

    TODO(stratified): when strategy='stratified', balance emotion counts
    across train/val/test buckets using per-user event-density statistics.
    Falls back to random for now with a UserWarning so callers notice.
    """
    if strategy not in ("random", "stratified"):
        raise ValueError(f"unknown strategy: {strategy!r}")
    if strategy == "stratified":
        warnings.warn(
            "split_users(strategy='stratified') not yet implemented — "
            "falling back to 'random'. Results will be reproducible from "
            "the seed but not label-balanced.",
            UserWarning,
            stacklevel=2,
        )
    return _split_users_random(users, ratios, rng)


def _temporal_slice_linear(df: pd.DataFrame,
                           ratios: tuple[float, float, float]) -> dict[str, pd.DataFrame]:
    """Slice df by row index at cumulative-ratio boundaries. Preserves
    source row order — caller must ensure df is sorted by timestamp_s."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"ratios must sum to 1.0, got {ratios} (sum={sum(ratios)})")
    n = len(df)
    n_train = int(round(ratios[0] * n))
    n_val   = int(round(ratios[1] * n))
    return {
        "train": df.iloc[:n_train].copy(),
        "val":   df.iloc[n_train:n_train + n_val].copy(),
        "test":  df.iloc[n_train + n_val:].copy(),
    }


def temporal_slice(df: pd.DataFrame,
                   ratios: tuple[float, float, float],
                   strategy: str = "linear") -> dict[str, pd.DataFrame]:
    """Within-user temporal slice for the per-user stage.

    TODO(stratified): when strategy='stratified', slice on event-id
    boundaries so each split contains comparable emotion coverage. Falls
    back to linear row-slicing for now.
    """
    if strategy not in ("linear", "stratified"):
        raise ValueError(f"unknown strategy: {strategy!r}")
    if strategy == "stratified":
        warnings.warn(
            "temporal_slice(strategy='stratified') not yet implemented — "
            "falling back to 'linear'.",
            UserWarning,
            stacklevel=2,
        )
    return _temporal_slice_linear(df, ratios)


def resolve_annotated_dir(user_folder: Path) -> Path:
    """Prefer the M3 `annotated/` subfolder (non-destructive M3 output);
    fall back to the raw user folder (M2 annotated mode writes labels there)."""
    ann = user_folder / "annotated"
    if (ann / "combined.csv").exists():
        return ann
    return user_folder


def _class_balance(df: pd.DataFrame) -> dict[str, int]:
    """Emotion-label histogram used for manifest summaries + verify cell."""
    if "target_label" not in df.columns:
        return {}
    counts = df["target_label"].value_counts().to_dict()
    return {str(k): int(v) for k, v in counts.items()}


def _write_split_csvs(out_dir: Path,
                      splits: dict[str, pd.DataFrame],
                      view_manifest: dict,
                      window_cfg: WindowConfig) -> dict:
    """Atomic .tmp + os.replace writer for one view's train/val/test CSVs
    plus the view manifest. Also invokes the windowing stub per phase.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    per_phase_info = {}
    for phase, df in splits.items():
        csv_path = out_dir / f"{phase}.csv"
        tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
        df.to_csv(tmp, index=False)
        os.replace(tmp, csv_path)
        per_phase_info[phase] = {
            "rows": int(len(df)),
            "class_balance": _class_balance(df),
            "windowing": apply_windowing(df, window_cfg,
                                         out_dir / f"windows_{phase}.npz"),
        }
    manifest = {**view_manifest, "phases": per_phase_info}
    mp = out_dir / "manifest.json"
    tmp = mp.with_suffix(mp.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str))
    os.replace(tmp, mp)
    return manifest


# ─── Inline self-tests: keep parser/split regressions loud in headless runs.
def _run_inline_tests() -> None:
    rng = np.random.default_rng(0)

    # split_users_random: shuffles deterministically under a seeded RNG.
    users = [{"user_id": f"user_{i:03d}"} for i in range(1, 6)]
    out = _split_users_random(users, (0.6, 0.2, 0.2), rng)
    assert len(out["train"]) == 3 and len(out["val"]) == 1 and len(out["test"]) == 1, out
    assert set(out["train"]) | set(out["val"]) | set(out["test"]) == {u["user_id"] for u in users}

    # Degenerate: 3 users at 60/20/20 → (2,1,0), test bucket empty, must raise.
    try:
        _split_users_random(users[:3], (0.6, 0.2, 0.2), np.random.default_rng(0))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on degenerate split")

    # temporal_slice_linear: row counts respect ratios.
    df = pd.DataFrame({"timestamp_s": np.arange(100), "target_label": ["baseline"] * 100})
    tsl = _temporal_slice_linear(df, (0.6, 0.2, 0.2))
    assert len(tsl["train"]) == 60 and len(tsl["val"]) == 20 and len(tsl["test"]) == 20

    # Scaffolds emit warnings but do not raise.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        split_users(users, (0.6, 0.2, 0.2), np.random.default_rng(0), strategy="stratified")
        assert any("stratified" in str(x.message) for x in w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        temporal_slice(df, (0.6, 0.2, 0.2), strategy="stratified")
        assert any("stratified" in str(x.message) for x in w)

    # apply_windowing stub: disabled returns disabled; enabled returns scaffolded.
    assert apply_windowing(df, WindowConfig(enabled=False), Path("/tmp/x.npz"))["status"] == "disabled"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = apply_windowing(df, WindowConfig(enabled=True), Path("/tmp/x.npz"))
        assert res["status"] == "scaffolded"
        assert any("scaffolded" in str(x.message) for x in w)

    print("code-helpers inline tests: OK")


_run_inline_tests()
'''

# ───────────────────────────── 5. md-menu ──────────────────────────────
MD_MENU = """## 2. Researcher menu — pick a run, set ratios, or skip

Three things the researcher decides:

1. **Which run** to split (by id, or auto-pick most recent annotated run).
2. **Ratios** — defaults are 60/20/20 for both global and per-user. Override by typing e.g. `70:15:15` into either ratios field.
3. **Whether to run M4 at all** — if data is too thin (<5 eligible annotated users), click **Skip M4**. The pipeline still runs without a split; M5+ can operate on the unsplit annotated run directly.

The *Advanced* accordion reveals scaffolded knobs for:
- **Strategy** — `random` (default) or `stratified (not implemented)` — the latter emits a warning and falls back to random.
- **Windowing** — `enabled` / `window_s` / `stride_s` / `label_strategy`. The values are recorded in the manifest today; the `.npz` files will be produced once `apply_windowing` is filled in."""

# ───────────────────────────── 6. code-menu ────────────────────────────
CODE_MENU = '''import ipywidgets as widgets
from IPython.display import HTML, display, clear_output

# Candidate runs — most recent first.
_run_candidates = sorted(
    [p.name for p in RUNS_ROOT.iterdir()
     if p.is_dir() and p.name.startswith("RUN-")],
    reverse=True,
)

run_dd = widgets.Dropdown(
    options=_run_candidates or ["(no runs found)"],
    value=_run_candidates[0] if _run_candidates else "(no runs found)",
    description="Run:",
    layout=widgets.Layout(width="450px"),
)

global_ratios_tx = widgets.Text(
    value="60:20:20",
    description="Global ratios:",
    placeholder="train:val:test (percents)",
    layout=widgets.Layout(width="350px"),
)

per_user_ratios_tx = widgets.Text(
    value="60:20:20",
    description="Per-user ratios:",
    placeholder="train:val:test (percents)",
    layout=widgets.Layout(width="350px"),
)

seed_tx = widgets.IntText(value=DEFAULT_SEED, description="Seed:",
                          layout=widgets.Layout(width="200px"))

# ── Advanced (scaffolded) — strategy + windowing. Collapsed by default.
strategy_dd = widgets.Dropdown(
    options=[("random", "random"),
             ("stratified (not implemented)", "stratified")],
    value="random",
    description="Strategy:",
    layout=widgets.Layout(width="350px"),
)
windowing_cb = widgets.Checkbox(value=False, description="Enable windowing (scaffolded)")
window_s_tx  = widgets.FloatText(value=30.0, description="window_s:",
                                 layout=widgets.Layout(width="200px"))
stride_s_tx  = widgets.FloatText(value=5.0, description="stride_s:",
                                 layout=widgets.Layout(width="200px"))
label_strat_dd = widgets.Dropdown(
    options=["majority", "first", "last", "sequence"],
    value="majority",
    description="label:",
    layout=widgets.Layout(width="250px"),
)
adv_box = widgets.VBox([
    strategy_dd,
    widgets.HTML("<hr style='margin:4px 0'>"),
    windowing_cb,
    widgets.HBox([window_s_tx, stride_s_tx, label_strat_dd]),
])
adv_accordion = widgets.Accordion(children=[adv_box])
adv_accordion.set_title(0, "Advanced (scaffolded — stratification + windowing)")
adv_accordion.selected_index = None   # collapsed by default

submit_btn = widgets.Button(description="Run M4", button_style="primary", icon="play")
skip_btn   = widgets.Button(description="Skip M4 — data not adequate",
                            button_style="warning", icon="forward")
menu_out   = widgets.Output()

def _parse_ratios(s: str) -> tuple[float, float, float]:
    parts = s.replace(",", ":").split(":")
    if len(parts) != 3:
        raise ValueError(f"ratios must have three parts separated by ':': {s!r}")
    nums = [float(x) for x in parts]
    total = sum(nums)
    if total <= 0:
        raise ValueError(f"ratios sum to zero: {s!r}")
    norm = tuple(x / total for x in nums)
    return norm  # type: ignore[return-value]

def _on_submit(_):
    with menu_out:
        clear_output()
        try:
            global M4_MODE, M4_RUN_ID, M4_GLOBAL_RATIOS, M4_PER_USER_RATIOS
            global M4_SEED, M4_STRATEGY, M4_WINDOW_CFG
            M4_MODE = "run"
            M4_RUN_ID = run_dd.value
            M4_GLOBAL_RATIOS   = _parse_ratios(global_ratios_tx.value)
            M4_PER_USER_RATIOS = _parse_ratios(per_user_ratios_tx.value)
            M4_SEED = int(seed_tx.value)
            M4_STRATEGY = strategy_dd.value
            M4_WINDOW_CFG = WindowConfig(
                enabled=bool(windowing_cb.value),
                window_s=float(window_s_tx.value),
                stride_s=float(stride_s_tx.value),
                label_strategy=str(label_strat_dd.value),
            )
            print(f"M4_RUN_ID = {M4_RUN_ID}")
            print(f"global ratios   = {M4_GLOBAL_RATIOS}")
            print(f"per-user ratios = {M4_PER_USER_RATIOS}")
            print(f"strategy        = {M4_STRATEGY}")
            print(f"windowing       = enabled={M4_WINDOW_CFG.enabled} "
                  f"window_s={M4_WINDOW_CFG.window_s} stride_s={M4_WINDOW_CFG.stride_s} "
                  f"label={M4_WINDOW_CFG.label_strategy}")
        except Exception as e:
            print(f"error: {e}")

def _on_skip(_):
    with menu_out:
        clear_output()
        global M4_MODE
        M4_MODE = "skip"
        print("M4 skipped — pipeline will continue without a split.")

submit_btn.on_click(_on_submit)
skip_btn.on_click(_on_skip)

display(
    run_dd, global_ratios_tx, per_user_ratios_tx, seed_tx,
    adv_accordion,
    widgets.HBox([submit_btn, skip_btn]),
    menu_out,
)
'''

# ─────────────────────── 7. code-menu-fallback ─────────────────────────
CODE_MENU_FALLBACK = '''def _count_eligible_users(run_path: Path) -> int:
    """Cheap eligibility peek used by the headless fallback: count
    annotated users (raw metadata.json says so OR annotated/ subfolder
    exists) that also have a combined.csv to read.
    """
    if not run_path.exists():
        return 0
    n = 0
    for ud in run_path.iterdir():
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        is_ann = False
        meta_p = ud / "metadata.json"
        if meta_p.exists():
            try:
                is_ann = bool(json.loads(meta_p.read_text()).get("is_annotated", False))
            except Exception:
                pass
        if not is_ann and (ud / "annotated" / "metadata.json").exists():
            is_ann = True
        has_comb = (ud / "annotated" / "combined.csv").exists() \\
                   or (ud / "combined.csv").exists()
        if is_ann and has_comb:
            n += 1
    return n


# Headless fallback: nbclient never clicks Submit, so if M4_MODE is not set
# we fill in sensible defaults against the most recent RUN-* that actually
# has enough eligible users for a non-degenerate global split. If none of
# the runs on disk qualify, set M4_SKIPPED so downstream cells no-op
# cleanly (no error, no stderr — M4 is optional in early prototyping).
if globals().get("M4_MODE") == "skip":
    M4_SKIPPED = True
    print("M4 skipped by researcher.")
elif globals().get("M4_MODE") is None:
    chosen = None
    for cand in _run_candidates:
        if _count_eligible_users(RUNS_ROOT / cand) >= MIN_USERS_FOR_GLOBAL:
            chosen = cand
            break
    if chosen is None:
        M4_SKIPPED = True
        print(
            f"M4 headless fallback: no run on disk has >= {MIN_USERS_FOR_GLOBAL} "
            "eligible (annotated + combined.csv) users; skipping M4. "
            "Generate more users via M2 (--n-users >= 5) or annotate more "
            "via M3, then re-run the notebook."
        )
    else:
        M4_MODE = "run"
        M4_RUN_ID = chosen
        M4_GLOBAL_RATIOS   = DEFAULT_GLOBAL_RATIOS
        M4_PER_USER_RATIOS = DEFAULT_PER_USER_RATIOS
        M4_SEED = DEFAULT_SEED
        M4_STRATEGY = "random"
        M4_WINDOW_CFG = WindowConfig()  # all defaults, enabled=False
        M4_SKIPPED = False
        print(f"M4 menu not submitted — headless fallback on {M4_RUN_ID}.")
else:
    M4_SKIPPED = False
    print(f"using M4_RUN_ID={M4_RUN_ID}")
'''

# ───────────────────────────── 8. code-load ────────────────────────────
CODE_LOAD = '''if M4_SKIPPED:
    print("(code-load skipped — M4 not running.)")
    run_folder = None
    users = []
else:
    run_folder = RUNS_ROOT / M4_RUN_ID
    if not run_folder.exists():
        raise FileNotFoundError(f"run folder not found: {run_folder}")

    users: list[dict] = []
    for user_folder in sorted(run_folder.iterdir()):
        if not user_folder.is_dir() or not user_folder.name.startswith("user_"):
            continue
        # Determine whether this user is annotated (raw metadata says so,
        # or M3 produced an annotated/ subfolder with metadata.json).
        raw_meta_p = user_folder / "metadata.json"
        raw_meta = json.loads(raw_meta_p.read_text()) if raw_meta_p.exists() else {}
        ann_meta_p = user_folder / "annotated" / "metadata.json"
        is_annotated = bool(raw_meta.get("is_annotated", False)) or ann_meta_p.exists()

        src_dir = resolve_annotated_dir(user_folder)
        combined_p = src_dir / "combined.csv"
        has_combined = combined_p.exists()
        duration_s = 0.0
        if has_combined:
            try:
                duration_s = float(pd.read_csv(combined_p, usecols=["timestamp_s"])
                                   ["timestamp_s"].iloc[-1])
            except Exception:
                duration_s = 0.0

        users.append({
            "user_id":      user_folder.name,
            "user_folder":  user_folder,
            "source_dir":   src_dir,
            "is_annotated": is_annotated,
            "has_combined": has_combined,
            "duration_s":   duration_s,
        })

    print(f"run_folder: {run_folder}")
    print(f"users found: {len(users)}")
    for u in users:
        loc = "annotated/" if u["source_dir"].name == "annotated" else "raw/"
        print(f"  - {u['user_id']:>10s}  annotated={u['is_annotated']}  "
              f"source={loc}  duration={u['duration_s']:.1f}s")
'''

# ─────────────────────── 9. md-eligibility ─────────────────────────────
MD_ELIGIBILITY = """## 3. Eligibility — annotated users only, and enough of them

M4 needs two things from the input run:

1. **Every user M4 uses must be annotated.** Un-annotated users are skipped with a note (run M3 on them first, or regenerate via M2 with `is_annotated=True`).
2. **At least `MIN_USERS_FOR_GLOBAL = 5` eligible users** for the by-user global split to be non-degenerate under 60/20/20 (3 train / 1 val / 1 test). Below this, the cell raises a clear error telling you to either acquire more users via M1 / M2, or click **Skip M4** in the menu.

> No silent fallback. A global "model" trained on fewer than 3 users and tested on 1 is not a model — it's a memoriser. If you need to prototype downstream on a tiny run, skip M4 and come back to it when you have enough children."""

# ─────────────────────── 10. code-eligibility ──────────────────────────
CODE_ELIGIBILITY = '''if M4_SKIPPED:
    print("(code-eligibility skipped — M4 not running.)")
    eligible = []
    skipped = []
else:
    eligible   = [u for u in users if u["is_annotated"] and u["has_combined"]]
    skipped    = [u for u in users if not (u["is_annotated"] and u["has_combined"])]

    rows_html = []
    for u in eligible:
        rows_html.append(
            f"<tr><td>{u['user_id']}</td>"
            f"<td><span style='color:#0a0;font-weight:bold'>eligible</span></td>"
            f"<td>{u['duration_s']:.1f}s</td></tr>"
        )
    for u in skipped:
        reason = "not annotated" if not u["is_annotated"] else "no combined.csv"
        rows_html.append(
            f"<tr><td>{u['user_id']}</td>"
            f"<td><span style='color:#c60'>skipped — {reason}</span></td>"
            f"<td>{u['duration_s']:.1f}s</td></tr>"
        )

    display(HTML(
        "<table style='border-collapse:collapse'>"
        "<thead><tr style='background:#eee'>"
        "<th style='padding:4px 12px;text-align:left'>user_id</th>"
        "<th style='padding:4px 12px;text-align:left'>status</th>"
        "<th style='padding:4px 12px;text-align:left'>duration</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html) +
        "</tbody></table>"
    ))

    if len(eligible) < MIN_USERS_FOR_GLOBAL:
        raise RuntimeError(
            f"M4 needs >= {MIN_USERS_FOR_GLOBAL} annotated users for a "
            f"non-degenerate by-user global split (currently: {len(eligible)}). "
            "Options: (a) generate more users via M2 (--n-users >= 5), "
            "(b) acquire more device data via M1, or "
            "(c) click 'Skip M4 — data not adequate' in the menu."
        )

    print(f"{len(eligible)} eligible user(s); {len(skipped)} skipped.")
'''

# ───────────────────────────── 11. md-global ───────────────────────────
MD_GLOBAL = """## 4. Global (population) split — by user

Users are shuffled with the seeded RNG, then the first 60% → train, next 20% → val, last 20% → test. Held-out val/test users are never seen during training, so downstream metrics actually measure generalisation.

The multimodal view row-concatenates each assigned user's `combined.csv` (64 Hz, all signals). The six unimodal views each row-concatenate that same assignment's `<SIGNAL>.csv` at native sample rate."""

# ───────────────────────────── 12. code-global ─────────────────────────
CODE_GLOBAL = '''if M4_SKIPPED:
    print("(code-global skipped — M4 not running.)")
    global_assignment = {"train": [], "val": [], "test": []}
    global_frames = {}
else:
    rng = np.random.default_rng(M4_SEED)
    global_assignment = split_users(
        eligible, tuple(M4_GLOBAL_RATIOS), rng, strategy=M4_STRATEGY,
    )
    print("Global by-user assignment:")
    for phase in ("train", "val", "test"):
        print(f"  {phase}: {global_assignment[phase]}")

    _by_uid = {u["user_id"]: u for u in eligible}

    def _concat_phase(phase_uids: list[str], file_name: str) -> pd.DataFrame:
        parts = []
        for uid in phase_uids:
            src = _by_uid[uid]["source_dir"] / file_name
            if not src.exists():
                continue
            df = pd.read_csv(src)
            df.insert(0, "user_id", uid)
            parts.append(df)
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)

    global_frames = {
        "multimodal": {
            phase: _concat_phase(global_assignment[phase], "combined.csv")
            for phase in ("train", "val", "test")
        },
    }
    for sig in SIGNAL_NAMES:
        global_frames[f"unimodal/{sig}"] = {
            phase: _concat_phase(global_assignment[phase], f"{sig}.csv")
            for phase in ("train", "val", "test")
        }

    print()
    print("Global frame sizes (rows):")
    for view, phases in global_frames.items():
        sizes = ", ".join(f"{p}={len(df)}" for p, df in phases.items())
        print(f"  {view:20s}  {sizes}")
'''

# ───────────────────────────── 13. md-per-user ─────────────────────────
MD_PER_USER = """## 5. Per-user (personalisation) split — temporal within-user

For each eligible user, we slice their `combined.csv` (and each `<SIGNAL>.csv`) by row order at cumulative ratio boundaries. First 60% of rows → train, next 20% → val, last 20% → test. Because source CSVs are stored in monotonically increasing `timestamp_s` order, this is equivalent to "first 60% of session time"."""

# ───────────────────────────── 14. code-per-user ───────────────────────
CODE_PER_USER = '''per_user_frames: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}

if M4_SKIPPED:
    print("(code-per-user skipped — M4 not running.)")
else:
    for u in eligible:
        uid = u["user_id"]
        src_dir = u["source_dir"]
        user_views: dict[str, dict[str, pd.DataFrame]] = {}

        combined_p = src_dir / "combined.csv"
        if combined_p.exists():
            df = pd.read_csv(combined_p)
            df.insert(0, "user_id", uid)
            user_views["multimodal"] = temporal_slice(
                df, tuple(M4_PER_USER_RATIOS), strategy="linear"
            )

        for sig in SIGNAL_NAMES:
            sp = src_dir / f"{sig}.csv"
            if not sp.exists():
                continue
            df = pd.read_csv(sp)
            df.insert(0, "user_id", uid)
            user_views[f"unimodal/{sig}"] = temporal_slice(
                df, tuple(M4_PER_USER_RATIOS), strategy="linear"
            )

        per_user_frames[uid] = user_views

    print("Per-user frame sizes (rows):")
    for uid, views in per_user_frames.items():
        print(f"  {uid}:")
        for view, phases in views.items():
            sizes = ", ".join(f"{p}={len(df)}" for p, df in phases.items())
            print(f"    {view:20s}  {sizes}")
'''

# ───────────────────────────── 15. code-finalise ───────────────────────
CODE_FINALISE = '''def _auto_split_id(splits_root: Path) -> str:
    """SPLIT-YYYYMMDD-HHMMSS-NNNN, NNNN = zero-padded running counter to keep
    multiple runs in the same second distinct."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in splits_root.glob(f"SPLIT-{stamp}-*")] if splits_root.exists() else []
    counter = len(existing) + 1
    return f"SPLIT-{stamp}-{counter:04d}"


def apply_split(run_folder: Path,
                eligible: list[dict],
                global_assignment: dict[str, list[str]],
                global_frames: dict,
                per_user_frames: dict,
                ratios_global: tuple[float, float, float],
                ratios_per_user: tuple[float, float, float],
                seed: int,
                strategy: str,
                window_cfg: WindowConfig) -> dict:
    """Pure function (no widgets) so nbclient/pytest can call it directly.

    Writes the SPLIT-*/ folder atomically: per-view .tmp + os.replace, then
    run-root manifest.json at the top. Returns a small report dict.
    """
    splits_root = run_folder / "splits"
    splits_root.mkdir(exist_ok=True)
    split_id = _auto_split_id(splits_root)
    split_dir = splits_root / split_id
    split_dir.mkdir()

    # Global — multimodal + unimodal/<SIGNAL>
    for view, phases in global_frames.items():
        out_dir = split_dir / "global" / view
        _write_split_csvs(
            out_dir,
            phases,
            view_manifest={
                "view": view,
                "stage": "global",
                "strategy": strategy,
                "ratios": list(ratios_global),
                "seed": seed,
                "users": global_assignment,
            },
            window_cfg=window_cfg,
        )

    # Per-user — multimodal + unimodal/<SIGNAL>
    for uid, views in per_user_frames.items():
        for view, phases in views.items():
            out_dir = split_dir / "per_user" / uid / view
            _write_split_csvs(
                out_dir,
                phases,
                view_manifest={
                    "view": view,
                    "stage": "per_user",
                    "user_id": uid,
                    "strategy": "linear",    # temporal_slice strategy
                    "ratios": list(ratios_per_user),
                },
                window_cfg=window_cfg,
            )

    # Top-level manifest — last, after every per-view write succeeded.
    manifest = {
        "split_id": split_id,
        "source_tag": SPLIT_SOURCE_TAG,
        "source_run": run_folder.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eligible_users": [u["user_id"] for u in eligible],
        "global": {
            "ratios":   list(ratios_global),
            "seed":     seed,
            "strategy": strategy,
            "users":    global_assignment,
        },
        "per_user": {
            "ratios":   list(ratios_per_user),
            "strategy": "linear",
        },
        "windowing": asdict(window_cfg),
    }
    mp = split_dir / "manifest.json"
    tmp = mp.with_suffix(mp.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str))
    os.replace(tmp, mp)

    return {
        "split_id":  split_id,
        "split_dir": split_dir,
        "n_users":   len(eligible),
        "n_global_views":   len(global_frames),
        "n_per_user_views": sum(len(v) for v in per_user_frames.values()),
    }


# Wire the "Save split" button (interactive) + headless fallback.
if M4_SKIPPED:
    _m4_save_report = None
    print("(code-finalise skipped — M4 not running.)")
else:
    _save_btn = widgets.Button(description="Save split", button_style="danger", icon="save")
    _save_out = widgets.Output()

    def _on_save(_):
        with _save_out:
            clear_output()
            report = apply_split(
                run_folder, eligible, global_assignment, global_frames, per_user_frames,
                tuple(M4_GLOBAL_RATIOS), tuple(M4_PER_USER_RATIOS),
                M4_SEED, M4_STRATEGY, M4_WINDOW_CFG,
            )
            print(f"wrote split: {report['split_dir']}")
            print(f"  users:            {report['n_users']}")
            print(f"  global views:     {report['n_global_views']}")
            print(f"  per-user views:   {report['n_per_user_views']}")

    _save_btn.on_click(_on_save)
    display(_save_btn, _save_out)

    # Headless fallback: if nbclient got here without anyone clicking Save,
    # apply the split now so the verify cell has something to check.
    if globals().get("_m4_save_report") is None:
        _m4_save_report = apply_split(
            run_folder, eligible, global_assignment, global_frames, per_user_frames,
            tuple(M4_GLOBAL_RATIOS), tuple(M4_PER_USER_RATIOS),
            M4_SEED, M4_STRATEGY, M4_WINDOW_CFG,
        )
        print(f"headless fallback wrote: {_m4_save_report['split_dir']}")
'''

# ───────────────────────────── 16. code-verify ─────────────────────────
CODE_VERIFY = '''if M4_SKIPPED or _m4_save_report is None:
    print("(code-verify skipped — M4 not running.)")
else:
    split_dir = _m4_save_report["split_dir"]
    print(f"verifying split: {split_dir}")

    top = json.loads((split_dir / "manifest.json").read_text())
    assert top["source_tag"] == SPLIT_SOURCE_TAG, top
    assert top["source_run"] == run_folder.name, top
    assert "strategy" in top["global"], top
    assert "windowing" in top, top
    assert set(top["global"]["users"].keys()) == {"train", "val", "test"}, top

    # Global: 1 multimodal + len(SIGNAL_NAMES) unimodal = 7 views.
    expected_global_views = 1 + len(SIGNAL_NAMES)
    found_global_views = 0
    for view_dir in sorted((split_dir / "global").rglob("manifest.json")):
        vm = json.loads(view_dir.read_text())
        assert vm["stage"] == "global", vm
        for phase in ("train", "val", "test"):
            assert (view_dir.parent / f"{phase}.csv").exists(), vm
            n = vm["phases"][phase]["rows"]
            assert n >= 0, vm
        found_global_views += 1
    assert found_global_views == expected_global_views, (
        f"expected {expected_global_views} global views, got {found_global_views}"
    )

    # Per-user: 1 multimodal + len(SIGNAL_NAMES) unimodal per eligible user.
    expected_per_user_views = len(eligible) * (1 + len(SIGNAL_NAMES))
    found_per_user_views = 0
    for view_dir in sorted((split_dir / "per_user").rglob("manifest.json")):
        vm = json.loads(view_dir.read_text())
        assert vm["stage"] == "per_user", vm
        for phase in ("train", "val", "test"):
            assert (view_dir.parent / f"{phase}.csv").exists(), vm
        found_per_user_views += 1
    assert found_per_user_views == expected_per_user_views, (
        f"expected {expected_per_user_views} per-user views, got {found_per_user_views}"
    )

    # Row-count conservation: sum of per-phase rows for the global multimodal
    # view equals the sum of combined.csv row counts for all eligible users.
    mm_dir = split_dir / "global" / "multimodal"
    mm_manifest = json.loads((mm_dir / "manifest.json").read_text())
    rows_in_splits = sum(mm_manifest["phases"][p]["rows"] for p in ("train", "val", "test"))
    rows_in_source = sum(
        len(pd.read_csv(u["source_dir"] / "combined.csv"))
        for u in eligible
    )
    assert rows_in_splits == rows_in_source, (
        f"row drift: splits={rows_in_splits} source={rows_in_source}"
    )

    print()
    print(f"verified {found_global_views} global + {found_per_user_views} per-user views.")
    print(f"multimodal row conservation: {rows_in_splits} == {rows_in_source}  OK")

    # Quick summary table.
    summary = []
    summary.append(("global/multimodal", "—",
                    mm_manifest["phases"]["train"]["rows"],
                    mm_manifest["phases"]["val"]["rows"],
                    mm_manifest["phases"]["test"]["rows"]))
    for uid in [u["user_id"] for u in eligible]:
        pu_mm = json.loads((split_dir / "per_user" / uid / "multimodal" / "manifest.json").read_text())
        summary.append((f"per_user/{uid}", "multimodal",
                        pu_mm["phases"]["train"]["rows"],
                        pu_mm["phases"]["val"]["rows"],
                        pu_mm["phases"]["test"]["rows"]))

    display(pd.DataFrame(summary, columns=["view", "kind", "train", "val", "test"]))
'''


def main() -> None:
    cells = [
        new_markdown_cell(MD_INTRO,          id="md-intro"),
        new_code_cell(CODE_SETUP,            id="code-setup"),
        new_markdown_cell(MD_DESIGN,         id="md-design"),
        new_code_cell(CODE_HELPERS,          id="code-helpers"),
        new_markdown_cell(MD_MENU,           id="md-menu"),
        new_code_cell(CODE_MENU,             id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,    id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,             id="code-load"),
        new_markdown_cell(MD_ELIGIBILITY,    id="md-eligibility"),
        new_code_cell(CODE_ELIGIBILITY,      id="code-eligibility"),
        new_markdown_cell(MD_GLOBAL,         id="md-global"),
        new_code_cell(CODE_GLOBAL,           id="code-global"),
        new_markdown_cell(MD_PER_USER,       id="md-per-user"),
        new_code_cell(CODE_PER_USER,         id="code-per-user"),
        new_code_cell(CODE_FINALISE,         id="code-finalise"),
        new_code_cell(CODE_VERIFY,           id="code-verify"),
    ]
    for c in cells:
        if c.cell_type == "code":
            c.outputs = []
            c.execution_count = None

    nb = new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python"},
    }
    nbformat.write(nb, NB_PATH)
    print(f"wrote {NB_PATH}  ({len(cells)} cells)")


if __name__ == "__main__":
    main()
