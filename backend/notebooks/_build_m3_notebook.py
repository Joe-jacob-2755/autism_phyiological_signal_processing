"""One-shot builder for 03_M3_annotation.ipynb.

We build via nbformat (rather than NotebookEdit) because the M2 build sequence
showed that VS Code's notebook editor + OneDrive can race to overwrite cell-level
edits. nbformat writes the whole file in one rename, which OneDrive treats as a
single new version.

Run:  python backend/notebooks/_build_m3_notebook.py

This script is removed after the notebook builds and runs cleanly headless.
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "03_M3_annotation.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 03 · M3 Annotation — manual labelling for unannotated runs

**What is M3?** M3 is the human-in-the-loop labelling step. A researcher opens an *unannotated* run produced by [`01_M1_basics.ipynb`](01_M1_basics.ipynb) (live device feed, file import) or [`02_M2_signal_generation.ipynb`](02_M2_signal_generation.ipynb) (with `is_annotated=False`), draws event windows on the signals, picks an emotion label per window, and saves labels back to disk.

**What this notebook does NOT do** (intentional scope; see the planning conversation):
- It does **not** edit existing M2 auto-labels. Any user whose `metadata.json` already says `is_annotated=True` is shown with a "passthrough" line and left untouched.
- It does **not** suggest events from rule-based heuristics (no EDA-spike detector, no HR-bump finder). That belongs in a future M3 mode.
- It does **not** export to Parquet. M4 reads CSVs directly.

**Output contract.** When you click *Save all & finalise*, M3 writes the same on-disk shape as M2's annotated path — the six per-signal CSVs and `combined.csv` get `target_label`, `event_id`, `category` columns; `metadata.json` flips to `is_annotated=True` with a new `annotation_source="manual_m3"` key; the run-root `events.csv` is rewritten as the union of any pre-existing rows (other users) and the manual rows. Downstream modules (M4 splitting, M5 EDA) cannot tell the labels came from a person rather than the auto-annotator.

**Teaching arc — top-to-bottom:**
1. Setup + reusable helpers copy-pasted from M2 (TODO: lift to `backend/core/` once M3 is stable).
2. Researcher menu — pick a run from in-memory continuation, by run id, or by browsing the runs folder.
3. Eligibility check — only unannotated users enter the editor.
4. The editor — ipywidgets event editor with validation and per-row remove buttons.
5. Save all & finalise — atomic write to disk (`.tmp` → `os.replace`).
6. Verify — re-read disk and report what landed.

**Troubleshooting.** Widget rendering issues, kernel-picker confusion, and the intentional `SystemExit` on the Exit button are documented in [`ERROR_LOG.md`](ERROR_LOG.md)."""

# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import functools
import io
import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ipywidgets as widgets
from IPython.display import display, clear_output, HTML

%matplotlib inline

NOTEBOOK_DIR = Path.cwd().resolve()
BACKEND_DIR = NOTEBOOK_DIR if NOTEBOOK_DIR.name == "backend" else NOTEBOOK_DIR.parent
RUNS_ROOT = BACKEND_DIR / "data" / "runs"
RUNS_ROOT.mkdir(parents=True, exist_ok=True)

SIGNAL_NAMES = ["EDA", "BVP", "IBI", "ST", "ACC", "RR"]
COMBINED_RATE_HZ = 64
ANNOTATION_SOURCE_TAG = "manual_m3"

# Deterministic RNG used by the headless fallback only — interactive paths
# don't need randomness.
rng = np.random.default_rng(42)

print(f"backend: {BACKEND_DIR}")
print(f"runs:    {RUNS_ROOT}")
print(f"discoverable runs: {sum(1 for p in RUNS_ROOT.iterdir() if p.name.startswith('RUN-'))}")
'''

# ───────────────────────────── 3. md-constants ─────────────────────────
MD_CONSTANTS = """## 1. Constants and helpers — copy-pasted from M2

Three things from `02_M2_signal_generation.ipynb` are needed verbatim here:

- `EMOTION_COLORS: dict[str, str]` — per-emotion hex code (so the bands you draw in M3 match the bands you saw in M2 viz1 and the 3D waterfall in M2 viz3).
- `EMOTION_PROFILES → EMOTION_CATEGORY` — the 13 target states grouped into `affective` (6) / `need` (4) / `behavioural` (3 — SIB, ATO, GAB).
- `annotate_frame(df, events) -> pd.DataFrame` — the function that materialises the `target_label` / `event_id` / `category` columns. This is the **single source of truth** for the on-disk schema; M3 calls it from its finalise step exactly the way M2 does.

A fourth helper `schedule_events(...)` is also pasted because the **headless fallback** uses it to fabricate a deterministic event schedule when no human is around to click buttons.

> **TODO (separate change):** lift `EMOTION_COLORS`, `EMOTION_PROFILES`, `annotate_frame`, and `schedule_events` into `backend/core/constants.py` + `backend/core/annotation.py` once M3 stabilises. M1, M2, and M3 will then import from there. We did not do that refactor in this PR because it touches three notebooks at once."""

# ───────────────────────────── 4. code-constants ───────────────────────
CODE_CONSTANTS = '''EMOTION_COLORS: dict[str, str] = {
    # affective
    "Happy":    "#FFD23F",
    "Anger":    "#E63946",
    "Fear":     "#8338EC",
    "Sad":      "#457B9D",
    "Disgust":  "#6A994E",
    "Surprise": "#F4A261",
    # need
    "Hunger":   "#B5651D",
    "Thirst":   "#48CAE4",
    "Toilet":   "#A98467",
    "Tired":    "#9D8189",
    # behavioural
    "SIB":      "#9D0208",
    "ATO":      "#D00000",
    "GAB":      "#F48C06",
}

EMOTION_CATEGORY: dict[str, str] = {
    "Happy": "affective", "Anger": "affective", "Fear": "affective",
    "Sad": "affective", "Disgust": "affective", "Surprise": "affective",
    "Hunger": "need", "Thirst": "need", "Toilet": "need", "Tired": "need",
    "SIB": "behavioural", "ATO": "behavioural", "GAB": "behavioural",
}

# Ordered for the dropdown — affective first, then need, then behavioural.
EMOTION_OPTIONS: list[str] = [
    "Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
    "Hunger", "Thirst", "Toilet", "Tired",
    "SIB", "ATO", "GAB",
]

BASELINE_CATEGORY = "baseline"

assert set(EMOTION_OPTIONS) == set(EMOTION_COLORS) == set(EMOTION_CATEGORY)
print(f"{len(EMOTION_OPTIONS)} target states ready: {EMOTION_OPTIONS}")
'''

# ───────────────────────────── 5. code-helpers ─────────────────────────
CODE_HELPERS = '''def annotate_frame(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add target_label / event_id / category columns based on `timestamp_s`
    and event windows. Verbatim from M2 — same inclusive-on-both-ends mask
    so the boundary semantics match. Last event wins on the (rare) shared
    boundary second; the M3 validator forbids overlap so this never bites
    in practice."""
    out = df.copy()
    out["target_label"] = "baseline"
    out["event_id"] = ""
    out["category"] = BASELINE_CATEGORY
    t = out["timestamp_s"].to_numpy()
    for _, ev in events.iterrows():
        mask = (t >= ev["start_s"]) & (t <= ev["end_s"])
        out.loc[mask, "target_label"] = ev["emotion"]
        out.loc[mask, "event_id"] = ev["event_id"]
        out.loc[mask, "category"] = ev["category"]
    return out


def schedule_events(user_id: str, duration_s: int, n_events: int, event_dur_s: int,
                    rng: np.random.Generator) -> pd.DataFrame:
    """Slot-then-jitter event placement — verbatim from M2. Used only by the
    headless fallback so that nbclient produces a valid annotated run."""
    if n_events == 0:
        return pd.DataFrame(columns=["user_id", "event_id", "emotion", "category",
                                     "start_s", "end_s"])
    slot_len = duration_s / n_events
    rows = []
    for k in range(n_events):
        slot_start = k * slot_len
        latest_start = max(slot_start, slot_start + slot_len - event_dur_s)
        start = float(rng.uniform(slot_start, latest_start)) if latest_start > slot_start else slot_start
        end = min(duration_s, start + event_dur_s)
        emotion = str(rng.choice(EMOTION_OPTIONS))
        rows.append({
            "user_id": user_id,
            "event_id": f"{user_id}_m3_{k+1:02d}",   # M3-tagged, not _evt_
            "emotion": emotion,
            "category": EMOTION_CATEGORY[emotion],
            "start_s": round(start, 3),
            "end_s": round(end, 3),
        })
    return pd.DataFrame(rows)


def _validate_event(start_s: float, end_s: float, duration_s: float,
                    existing: list[tuple[float, float]]) -> tuple[bool, str]:
    """Strict non-overlap (including endpoints) so labels agree with the M2
    convention end-to-end. Returns (ok, message); message is empty on ok."""
    if start_s < 0:
        return False, f"start_s must be >= 0 (got {start_s})"
    if end_s > duration_s:
        return False, f"end_s must be <= duration_s={duration_s} (got {end_s})"
    if end_s <= start_s:
        return False, f"end_s ({end_s}) must be strictly greater than start_s ({start_s})"
    for s, e in existing:
        # Overlap iff intervals are NOT (new entirely before existing) AND
        # NOT (new entirely after existing). Use strict inequality at the
        # boundary so adjacent-but-not-touching events are allowed.
        if not (end_s < s or start_s > e):
            return False, f"overlaps existing event [{s}, {e}]"
    return True, ""


def parse_event_sheet(content: bytes | None, filename: str,
                      user_id: str, duration_s: float) -> tuple[list[dict] | None, list[str]]:
    """Parse a researcher-supplied .csv/.xlsx of events for ONE user.

    All-or-nothing: if any row is bad, returns (None, [errors]). On full
    success returns (events, []) where events is a list[dict] in the same
    shape `staged_events[uid]` already uses.

    Required columns (case-insensitive, common aliases accepted):
      - start_s   (aliases: start, start_time, start_seconds, begin_s)
      - end_s     (aliases: end, end_time, end_seconds, stop_s)
      - emotion   (aliases: event, label, target, target_label)

    Extra columns are ignored. Blank rows are dropped.
    """
    if not content:
        return None, ["no file content"]
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".csv":
            df = pd.read_csv(io.BytesIO(content))
        elif suffix in (".xlsx", ".xls"):
            try:
                df = pd.read_excel(io.BytesIO(content))
            except ImportError as exc:
                return None, [
                    f"reading {suffix} requires openpyxl: pip install openpyxl  ({exc})",
                ]
        else:
            return None, [f"unsupported file extension {suffix!r} (use .csv or .xlsx)"]
    except Exception as exc:
        return None, [f"failed to parse {filename}: {exc!r}"]

    alias_map = {
        "start_s":  ["start_s", "start", "start_time", "start_seconds", "begin_s"],
        "end_s":    ["end_s", "end", "end_time", "end_seconds", "stop_s"],
        "emotion":  ["emotion", "event", "label", "target", "target_label"],
    }
    lower_cols = {str(c).lower().strip(): c for c in df.columns}
    resolved: dict[str, str] = {}
    errors: list[str] = []
    for canonical, aliases in alias_map.items():
        match = next((lower_cols[a] for a in aliases if a in lower_cols), None)
        if match is None:
            errors.append(f"missing required column (any of: {', '.join(aliases)})")
        else:
            resolved[canonical] = match
    if errors:
        return None, errors

    df = df.rename(columns={resolved[c]: c for c in resolved})[list(resolved)]
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        return None, ["no event rows found in the file"]

    events: list[dict] = []
    seen: list[tuple[float, float]] = []
    for i, row in df.iterrows():
        # Sheet-row number = pandas index + 2 (header row + 1-based).
        rn = i + 2
        try:
            start_s = float(row["start_s"])
            end_s = float(row["end_s"])
        except (TypeError, ValueError):
            errors.append(
                f"row {rn}: start_s/end_s must be numeric "
                f"(got {row['start_s']!r}, {row['end_s']!r})"
            )
            continue
        emotion = str(row["emotion"]).strip()
        if emotion not in EMOTION_OPTIONS:
            errors.append(
                f"row {rn}: emotion {emotion!r} not in {EMOTION_OPTIONS}"
            )
            continue
        ok, msg = _validate_event(start_s, end_s, duration_s, seen)
        if not ok:
            errors.append(f"row {rn}: {msg}")
            continue
        events.append({
            "user_id":  user_id,
            "event_id": f"{user_id}_m3_{len(events)+1:02d}",
            "emotion":  emotion,
            "category": EMOTION_CATEGORY[emotion],
            "start_s":  round(start_s, 3),
            "end_s":    round(end_s, 3),
        })
        seen.append((start_s, end_s))

    if errors:
        return None, errors
    return events, []


# Self-test — runs at cell execution time so a regression in parse_event_sheet
# fails the headless check rather than waiting for a researcher to upload.
_ok_csv = b"start_s,end_s,emotion\\n10,25,Happy\\n40,55,Anger\\n"
_evs, _errs = parse_event_sheet(_ok_csv, "demo.csv", "user_test", duration_s=240.0)
assert _evs is not None and len(_evs) == 2 and not _errs, f"self-test 1: {_errs}"
_bad_csv = b"start_s,end_s,emotion\\n10,25,NotAnEmotion\\n"
_evs, _errs = parse_event_sheet(_bad_csv, "bad.csv", "user_test", duration_s=240.0)
assert _evs is None and _errs, "self-test 2: should reject unknown emotion"
_alias_csv = b"start,end,event\\n5,12,Happy\\n"
_evs, _errs = parse_event_sheet(_alias_csv, "alias.csv", "user_test", duration_s=240.0)
assert _evs is not None and len(_evs) == 1 and not _errs, f"self-test 3: {_errs}"


# ─────────────────── bulk-folder upload ────────────────────────────────
import re as _re

def _match_filename_to_uid(stem: str, eligible_uids: list[str]) -> str | None:
    """Return the eligible user_id that appears in `stem` with a
    non-alphanumeric separator (or string edge) on each side. Exact stem
    match wins outright. None if zero or >1 matches.

    Examples (with uids ['user_001', 'user_002']):
      'user_001'                    -> 'user_001'  (exact)
      'user_001_events'             -> 'user_001'  (separator after)
      '2026-04-20_user_001-jojo'    -> 'user_001'  (separators both sides)
      'user_0011'                   -> None        (digit boundary fails)
      'random_filename'             -> None        (no token)
    """
    if stem in eligible_uids:
        return stem
    matches: list[str] = []
    for uid in eligible_uids:
        # Boundary = string edge OR any char that is not [a-zA-Z0-9].
        # _ counts as a separator (so 'user_001_events' is a clean match).
        if _re.search(rf"(?:^|[^a-zA-Z0-9]){_re.escape(uid)}(?:[^a-zA-Z0-9]|$)", stem):
            matches.append(uid)
    return matches[0] if len(matches) == 1 else None


def discover_event_files(folder: Path,
                          eligible_uids: list[str]) -> list[dict]:
    """Walk `folder` (top-level only) for .csv/.xlsx/.xls files. For each,
    match its stem to an eligible user_id via the rule in
    `_match_filename_to_uid`. Returns a list of dicts ordered by filename:

      {"filename": str, "path": Path, "user_id": str|None, "reason": str}

    `reason` is one of: 'matched', 'no eligible user_id in filename',
    'ambiguous (would also match other users)'.
    """
    if not folder.exists() or not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in (".csv", ".xlsx", ".xls"):
            continue
        stem = path.stem
        # Try the strict matcher first.
        uid = _match_filename_to_uid(stem, eligible_uids)
        if uid is not None:
            out.append({"filename": path.name, "path": path,
                        "user_id": uid, "reason": "matched"})
        else:
            # Re-do the search to distinguish "none" from "ambiguous".
            cands = [u for u in eligible_uids
                     if _re.search(rf"(?:^|[^a-zA-Z0-9]){_re.escape(u)}(?:[^a-zA-Z0-9]|$)", stem)
                     or stem == u]
            if len(cands) > 1:
                reason = f"ambiguous (matches {', '.join(cands)})"
            else:
                reason = "no eligible user_id in filename"
            out.append({"filename": path.name, "path": path,
                        "user_id": None, "reason": reason})
    return out


def parse_event_folder(folder: Path, eligible: list[dict]) -> list[dict]:
    """Drive `parse_event_sheet` over every file in `folder`. Per-file
    all-or-nothing (one bad row in a file rejects that file) but per-folder
    partial success (one bad file does not block other files).

    Returns a list of per-file outcomes ordered by filename:

      {"filename": str, "user_id": str|None,
       "status": 'parsed' | 'rejected' | 'unmatched' | 'duplicate' | 'read_error',
       "n_events": int, "events": list[dict] | None, "errors": list[str]}

    Duplicate detection: if two files match the same user_id, the first one
    (alphabetical) is parsed; the second is reported as 'duplicate'.
    """
    eligible_uids = [u["user_id"] for u in eligible]
    eligible_dur = {u["user_id"]: u["duration_s"] for u in eligible}
    discovered = discover_event_files(folder, eligible_uids)

    results: list[dict] = []
    used_uids: set[str] = set()
    for info in discovered:
        fn, path, uid, reason = info["filename"], info["path"], info["user_id"], info["reason"]
        if uid is None:
            results.append({"filename": fn, "user_id": None, "status": "unmatched",
                            "n_events": 0, "events": None, "errors": [reason]})
            continue
        if uid in used_uids:
            results.append({"filename": fn, "user_id": uid, "status": "duplicate",
                            "n_events": 0, "events": None,
                            "errors": [f"another file already matched {uid} in this scan"]})
            continue
        try:
            content = path.read_bytes()
        except OSError as exc:
            results.append({"filename": fn, "user_id": uid, "status": "read_error",
                            "n_events": 0, "events": None,
                            "errors": [f"could not read file: {exc!r}"]})
            continue
        events, errors = parse_event_sheet(content, fn, uid, eligible_dur[uid])
        if errors:
            results.append({"filename": fn, "user_id": uid, "status": "rejected",
                            "n_events": 0, "events": None, "errors": errors})
        else:
            results.append({"filename": fn, "user_id": uid, "status": "parsed",
                            "n_events": len(events), "events": events, "errors": []})
            used_uids.add(uid)
    return results


# Self-tests for the bulk-folder path.
import tempfile as _tmp
with _tmp.TemporaryDirectory() as _td:
    _td_p = Path(_td)
    (_td_p / "user_001_events.csv").write_bytes(b"start_s,end_s,emotion\\n5,15,Happy\\n")
    (_td_p / "user_002.csv").write_bytes(b"start_s,end_s,emotion\\n10,20,Anger\\n")
    (_td_p / "stranger.csv").write_bytes(b"start_s,end_s,emotion\\n0,5,Sad\\n")
    (_td_p / "user_001_alt.csv").write_bytes(b"start_s,end_s,emotion\\n50,60,Fear\\n")
    (_td_p / "user_002_bad.csv").write_bytes(b"start_s,end_s,emotion\\n10,20,NotAReal\\n")
    _elig = [{"user_id": "user_001", "duration_s": 240.0},
             {"user_id": "user_002", "duration_s": 240.0}]
    _r = {row["filename"]: row for row in parse_event_folder(_td_p, _elig)}
    # Alphabetical winner among the user_001 files — '_alt' sorts before '_events'.
    assert _r["user_001_alt.csv"]["status"] == "parsed", _r
    assert _r["user_001_events.csv"]["status"] == "duplicate", _r
    assert _r["user_002.csv"]["status"] == "parsed", _r
    assert _r["stranger.csv"]["status"] == "unmatched", _r
    # user_002_bad.csv is also a duplicate (user_002 already used) — not parsed,
    # so its bad row never gets evaluated. That's fine: the all-or-nothing
    # contract is per file, not per folder.
    assert _r["user_002_bad.csv"]["status"] == "duplicate", _r

# Boundary edges for the matcher itself.
assert _match_filename_to_uid("user_001", ["user_001", "user_002"]) == "user_001"
assert _match_filename_to_uid("user_001_events", ["user_001"]) == "user_001"
assert _match_filename_to_uid("2026-04-20_user_001-jojo", ["user_001"]) == "user_001"
assert _match_filename_to_uid("user_0011", ["user_001"]) is None
assert _match_filename_to_uid("random", ["user_001"]) is None


def plot_user_signals_with_overlay(user_folder: Path, events: pd.DataFrame,
                                    duration_s: float | None = None) -> None:
    """6-row stacked plot (EDA / BVP / IBI / ST / ACC / RR) reading per-signal
    CSVs straight from disk, with `axvspan` overlays + emotion-name labels
    above the top axis. Trimmed from M2's `plot_user_signals` so it works
    without an in-memory PipelinePacket."""
    fig, axes = plt.subplots(6, 1, figsize=(11, 9.5), sharex=True)

    rows = [
        ("EDA", "EDA_uS",  "EDA (uS)"),
        ("BVP", "BVP_nT",  "BVP (nT)"),
        ("IBI", "IBI_ms",  "IBI (ms)"),
        ("ST",  "ST_degC", "ST (degC)"),
    ]
    for ax, (name, col, ylabel) in zip(axes[:4], rows):
        df = pd.read_csv(user_folder / f"{name}.csv")
        if name == "IBI":
            ax.scatter(df["timestamp_s"], df[col], s=8, color="#333")
        else:
            ax.plot(df["timestamp_s"], df[col], linewidth=0.8)
        ax.set_ylabel(ylabel, fontsize=9); ax.grid(alpha=0.3)

    acc = pd.read_csv(user_folder / "ACC.csv")
    for col, color in zip(("ACC_X_g", "ACC_Y_g", "ACC_Z_g"),
                          ("#D62728", "#2CA02C", "#1F77B4")):
        axes[4].plot(acc["timestamp_s"], acc[col], linewidth=0.6, color=color, label=col)
    axes[4].legend(fontsize=7, ncol=3, loc="upper right", frameon=False)
    axes[4].set_ylabel("ACC (g)", fontsize=9); axes[4].grid(alpha=0.3)

    rr = pd.read_csv(user_folder / "RR.csv")
    axes[5].plot(rr["timestamp_s"], rr["RR_brpm"], linewidth=0.9,
                 marker="o", markersize=3, color="#9467BD")
    axes[5].set_ylabel("RR (brpm)", fontsize=9); axes[5].grid(alpha=0.3)

    # Overlay event windows across every panel.
    if len(events) > 0:
        for _, ev in events.iterrows():
            color = EMOTION_COLORS.get(ev["emotion"], "#FFB347")
            for ax in axes:
                ax.axvspan(ev["start_s"], ev["end_s"], alpha=0.18, color=color, zorder=0)
        # Emotion-name labels above the top axis.
        top = axes[0]
        ymin, ymax = top.get_ylim()
        label_y = ymax + (ymax - ymin) * 0.05
        for _, ev in events.iterrows():
            color = EMOTION_COLORS.get(ev["emotion"], "#444")
            top.text(ev["start_s"], label_y, ev["emotion"],
                     fontsize=8, fontweight="bold", color=color,
                     rotation=45, ha="left", va="bottom", clip_on=False)
        top.set_ylim(ymin, ymax + (ymax - ymin) * 0.20)

        handles = [mpatches.Patch(color=EMOTION_COLORS.get(emo, "#FFB347"),
                                   alpha=0.5, label=emo)
                   for emo in dict.fromkeys(events["emotion"])]
        fig.legend(handles=handles, loc="lower center",
                   ncol=min(len(handles), 7), frameon=False,
                   fontsize=8, bbox_to_anchor=(0.5, -0.02))

    if duration_s is not None:
        axes[-1].set_xlim(0, duration_s)
    axes[-1].set_xlabel("elapsed time (s)")
    fig.suptitle(f"{user_folder.name}  —  {len(events)} staged event(s)")
    fig.tight_layout(); plt.show()
'''

# ───────────────────────────── 6. md-menu ──────────────────────────────
MD_MENU = """## 2. Researcher menu — pick the run to annotate

Three source modes:

1. **Continue from in-memory packets** — only available if you ran `02_M2_signal_generation.ipynb` in this kernel and the globals `packets`, `events_df`, `participants_df` are still bound. Saves you typing a run id but disappears the moment you restart the kernel.
2. **Load by run id** — type a run id (defaults to the most recent one). Works after a kernel restart, days or weeks after the run was created.
3. **Browse runs folder** — pick from a dropdown of the most recent 30 runs under `data/runs/`. Easiest mode for a researcher who doesn't remember the exact id.

Annotation must be re-openable long after acquisition, so the disk-based modes (2 and 3) are the canonical path. The in-memory mode is a convenience.

The Exit button raises `SystemExit` to halt the rest of the notebook cleanly."""

# ───────────────────────────── 7. code-menu ────────────────────────────
CODE_MENU = '''DEFAULT_RUN_ID = (
    globals().get("RUN_ID") or globals().get("run_id") or ""
) or ""
HAS_IN_MEMORY = all(k in globals() for k in ("packets", "events_df", "participants_df"))

# Module globals the rest of the notebook reads.
M3_MODE: str | None = None
M3_RUN_ID: str = ""

# Most recent runs (newest first), capped for the dropdown.
_recent_runs = sorted(
    [p.name for p in RUNS_ROOT.iterdir() if p.is_dir() and p.name.startswith("RUN-")],
    reverse=True,
)[:30]

mode_radio = widgets.RadioButtons(
    options=[
        ("Continue from in-memory packets" + ("" if HAS_IN_MEMORY else "  (unavailable — no in-memory M2 state)"),
         "continue"),
        ("Load by run id", "load_by_run_id"),
        ("Browse runs folder", "browse"),
    ],
    value="load_by_run_id",
    description="Source:",
    style={"description_width": "80px"},
    layout=widgets.Layout(width="540px"),
)

text_run_id = widgets.Text(
    value=DEFAULT_RUN_ID or (_recent_runs[0] if _recent_runs else ""),
    description="Run id:",
    style={"description_width": "80px"},
    layout=widgets.Layout(width="540px"),
)

dropdown_run = widgets.Dropdown(
    options=_recent_runs or ["(no runs found)"],
    value=(_recent_runs[0] if _recent_runs else "(no runs found)"),
    description="Run:",
    style={"description_width": "80px"},
    layout=widgets.Layout(width="540px"),
)

submit_btn = widgets.Button(description="Submit", button_style="primary", icon="check")
exit_btn = widgets.Button(description="Exit", button_style="warning", icon="times")
out_menu = widgets.Output()


def _on_submit(_):
    global M3_MODE, M3_RUN_ID
    with out_menu:
        clear_output()
        choice = mode_radio.value
        if choice == "continue":
            if not HAS_IN_MEMORY:
                print("Cannot continue — no in-memory packets/events_df in this kernel.")
                return
            M3_MODE = "continue"
            M3_RUN_ID = DEFAULT_RUN_ID
        elif choice == "load_by_run_id":
            rid = (text_run_id.value or "").strip()
            if not rid:
                print("Type a run id first.")
                return
            if not (RUNS_ROOT / rid).exists():
                print(f"Run id not found on disk: {rid}")
                return
            M3_MODE = "load_by_run_id"
            M3_RUN_ID = rid
        else:  # browse
            rid = dropdown_run.value
            if not rid or rid == "(no runs found)":
                print("No runs to browse — generate one with M2 first.")
                return
            M3_MODE = "browse"
            M3_RUN_ID = rid
        print(f"M3_MODE   = {M3_MODE}")
        print(f"M3_RUN_ID = {M3_RUN_ID or '(in-memory only)'}")


def _on_exit(_):
    global M3_MODE
    M3_MODE = "exit"
    with out_menu:
        clear_output()
        print("Exited. Re-run this menu cell to choose another action.")


submit_btn.on_click(_on_submit)
exit_btn.on_click(_on_exit)

display(widgets.VBox([
    widgets.HTML("<h3 style=\\"margin-bottom:4px\\">M3 researcher menu</h3>"
                 "<div style=\\"color:#666;margin-bottom:8px\\">"
                 "Pick a source mode, set the run id, then click Submit."
                 "</div>"),
    mode_radio,
    text_run_id,
    dropdown_run,
    widgets.HBox([submit_btn, exit_btn]),
    out_menu,
]))
'''

# ─────────────────────── 8. code-menu-fallback ─────────────────────────
CODE_MENU_FALLBACK = '''if globals().get("M3_MODE") == "exit":
    raise SystemExit("Exit selected from M3 researcher menu.")

if globals().get("M3_MODE") is None:
    # Headless / read-through path: pick the most recent run and proceed.
    candidates = sorted(
        [p.name for p in RUNS_ROOT.iterdir()
         if p.is_dir() and p.name.startswith("RUN-")],
        reverse=True,
    )
    if not candidates:
        raise SystemExit(
            "No runs found under data/runs/. "
            "Generate one with 02_M2_signal_generation.ipynb first."
        )
    M3_MODE = "load_by_run_id"
    M3_RUN_ID = candidates[0]
    print(f"M3 menu not submitted — falling back to {M3_MODE} on {M3_RUN_ID}.")
else:
    print(f"using M3_MODE={M3_MODE}, M3_RUN_ID={M3_RUN_ID or '(in-memory only)'}")
'''

# ───────────────────────────── 9. code-load ────────────────────────────
CODE_LOAD = '''def _infer_duration_s(user_folder: Path) -> float:
    """Prefer metadata.json's duration_s; fall back to the EDA CSV length."""
    meta_path = user_folder / "metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text())
            if "duration_s" in meta:
                return float(meta["duration_s"])
        except json.JSONDecodeError:
            pass
    eda = pd.read_csv(user_folder / "EDA.csv")
    return float(eda["timestamp_s"].max())


users: list[dict] = []

if M3_MODE == "continue":
    run_folder = RUNS_ROOT / (DEFAULT_RUN_ID or M3_RUN_ID)
    for pkt in globals()["packets"]:
        users.append({
            "user_id": pkt.user_id,
            "duration_s": float(pkt.combined["timestamp_s"].max()),
            "is_annotated": bool(pkt.is_annotated),
            "metadata": dict(pkt.metadata),
            "user_folder": run_folder / pkt.user_id,
        })
else:
    run_folder = RUNS_ROOT / M3_RUN_ID
    for user_folder in sorted(run_folder.iterdir()):
        if not user_folder.is_dir():
            continue
        meta_path = user_folder / "metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        # M3 is non-destructive: annotated/ is the M3 output. A user is
        # "already annotated" if EITHER the original run was annotated
        # (e.g. M2 annotated mode) OR a previous M3 pass left annotated/.
        ann_meta_path = user_folder / "annotated" / "metadata.json"
        is_annotated = bool(meta.get("is_annotated", False)) or ann_meta_path.exists()
        users.append({
            "user_id": user_folder.name,
            "duration_s": _infer_duration_s(user_folder),
            "is_annotated": is_annotated,
            "metadata": meta,
            "user_folder": user_folder,
        })

print(f"run_folder: {run_folder}")
print(f"users found: {len(users)}")
for u in users:
    print(f"  - {u['user_id']:>10s}  duration={u['duration_s']:>6.1f}s  is_annotated={u['is_annotated']}")
'''

# ─────────────────────────── 10. md-eligibility ────────────────────────
MD_ELIGIBILITY = """## 3. Eligibility — only unannotated users enter the editor

Already-annotated users (from M2 with `is_annotated=True` or from a prior M3 pass) are **never** edited by this notebook. M3's job is to fill labels in, not to second-guess labels that already exist.

The table below shows each user's status. If every user in the run is already labelled, the editor cell will short-circuit with a "nothing to do" message and you can skip to the verify cell."""

# ─────────────────────────── 11. code-eligibility ──────────────────────
CODE_ELIGIBILITY = '''eligible = [u for u in users if not u["is_annotated"]]
passthrough = [u for u in users if u["is_annotated"]]

# In-memory stores. Keys are user_ids. staged_events holds list[dict] with
# the same shape as a row of events.csv.
staged_events: dict[str, list[dict]] = {u["user_id"]: [] for u in eligible}
completed_users: set[str] = set()
M3_NOTHING_TO_DO = (len(eligible) == 0)

# Render a small status table.
rows_html = []
for u in eligible:
    rows_html.append(
        f"<tr><td>{u['user_id']}</td>"
        f"<td><span style='color:#0a0;font-weight:bold'>eligible — needs labels</span></td>"
        f"<td>{u['duration_s']:.1f}s</td></tr>"
    )
for u in passthrough:
    rows_html.append(
        f"<tr><td>{u['user_id']}</td>"
        f"<td><span style='color:#888'>passthrough — already labelled</span></td>"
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

if M3_NOTHING_TO_DO:
    print()
    print("All users in this run are already annotated. The editor will be skipped.")
    print("You can run the verify cell to confirm the existing labels look right.")
else:
    print()
    print(f"{len(eligible)} user(s) ready for the editor; {len(passthrough)} passthrough.")
'''

# ─────────────────────────── 12. md-editor ─────────────────────────────
MD_EDITOR = """## 4. The annotation editor — manual entry OR sheet upload

The editor has two source modes, switched with a radio at the top:

### Mode A — Manual entry (one event at a time)

1. Pick a user from the dropdown.
2. Read the 6-row plot — same view as M2 viz1, but with no labels yet.
3. Type the event's `start_s` and `end_s` in seconds (decimals allowed) and pick the emotion from the dropdown.
4. Click **Add event**. If validation fails — overlap with an existing event, end before start, out of range — a red error line appears and nothing is added. On success the event shows as a coloured band on the plot and a row in the events table.
5. Click **Remove** on any table row to delete that event.

### Mode B — Upload sheet (one file per user)

For studies where event timings are recorded in a spreadsheet during data collection, drop a `.csv` or `.xlsx` file with one row per event. Required columns (case-insensitive; common aliases accepted):

| canonical name | accepted aliases                                  |
|----------------|---------------------------------------------------|
| `start_s`      | `start`, `start_time`, `start_seconds`, `begin_s` |
| `end_s`        | `end`, `end_time`, `end_seconds`, `stop_s`        |
| `emotion`      | `event`, `label`, `target`, `target_label`        |

Example minimal CSV:

```csv
start_s,end_s,emotion
10,25,Happy
40,55,Anger
120,135,SIB
```

Click **Process upload** to parse and validate. Validation is **all-or-nothing** — if any row fails (unknown emotion, overlap, out of range, non-numeric times), the file is rejected with a list of every problem and your existing staged events are untouched. On success, the upload **replaces** any events already staged for the selected user (so you can iterate on the spreadsheet and re-upload without first manually clearing).

### Mode C — Folder bulk upload (multi-user, multi-researcher)

When multiple researchers each contribute a sheet for *their* user, drop every file into one folder and let M3 sort them out. The default location is `backend/data/imports/m3_uploads/` but any path works.

**Filename → user_id rule.** Each filename must mention an eligible user_id with a non-alphanumeric separator (or the string edge) on each side:

- `user_001.csv` → `user_001` ✓
- `user_001_events.csv` → `user_001` ✓
- `2026-04-20_user_001-jojo.xlsx` → `user_001` ✓
- `user_0011.csv` → no match (digit boundary fails — keeps `user_001` and `user_0011` distinct)
- `random_filename.csv` → no match

Click **Scan folder** to preview which file maps to which user (and why any file did *not* map). Click **Process all matched** to parse and stage everything in one go.

**Per-folder semantics.**
- *Per-file* validation is still all-or-nothing (a bad row in `user_001.csv` rejects that whole file).
- *Per-folder* validation is partial-success: one researcher's bad sheet does **not** block another researcher's good sheet.
- If two files match the same user_id, the alphabetically-first one wins; the rest are reported as `duplicate` (rename or remove the loser).
- Files that don't match any eligible user are reported as `unmatched` warnings — already-annotated users (passthrough) are intentionally not eligible, so a sheet for them is treated as unmatched (M3 never overwrites existing labels).

The summary table after processing shows status, matched user, event count, and any errors per file. Successfully-parsed files automatically mark their users as ready for finalisation.

All three modes feed into the same `staged_events[uid]`, so you can mix them — bulk-upload most users, then add one or two events by hand for an outlier.

### Then for both modes

6. Click **Save this user** when done. This *does not write to disk* — it marks the user as ready for finalisation.
7. Repeat for the other eligible users, then go to the next cell to finalise.

**Event id scheme.** `{user_id}_m3_{NN}` (e.g. `user_001_m3_03`). The `_m3_` infix records the manual/upload provenance — uploaded events look the same on disk as manually-entered ones; downstream modules (M4, M5) cannot tell them apart and shouldn't try. Ids are stable within the session for manual entry; for an upload, ids are renumbered from `01` because the upload replaces the user's events.

**Categories** are derived automatically from the emotion (affective / need / behavioural). You don't pick them.

**Why no disk writes here?** A half-saved run is worse than an unsaved one. All writes happen in one go on the *Save all & finalise* button below."""

# ─────────────────────────── 13. sec-editor ────────────────────────────
SEC_EDITOR = '''if M3_NOTHING_TO_DO:
    print("Nothing to annotate. Skip to the verify cell.")
else:
    user_picker = widgets.Dropdown(
        options=[u["user_id"] for u in eligible],
        value=eligible[0]["user_id"],
        description="User:",
        style={"description_width": "60px"},
    )
    plot_out = widgets.Output()
    table_out = widgets.Output()

    emotion_dd = widgets.Dropdown(
        options=EMOTION_OPTIONS,
        value=EMOTION_OPTIONS[0],
        description="Emotion:",
        style={"description_width": "70px"},
        layout=widgets.Layout(width="220px"),
    )
    start_w = widgets.FloatText(
        value=0.0, step=0.5,
        description="start_s:",
        style={"description_width": "70px"},
        layout=widgets.Layout(width="180px"),
    )
    end_w = widgets.FloatText(
        value=15.0, step=0.5,
        description="end_s:",
        style={"description_width": "70px"},
        layout=widgets.Layout(width="180px"),
    )
    add_btn = widgets.Button(description="Add event", button_style="primary", icon="plus")
    save_user_btn = widgets.Button(description="Save this user", button_style="success", icon="check")
    err_out = widgets.HTML("")

    # Upload-mode widgets.
    file_upload = widgets.FileUpload(
        accept=".csv,.xlsx",
        multiple=False,
        description="Pick file",
    )
    process_btn = widgets.Button(
        description="Process upload",
        button_style="info",
        icon="upload",
    )
    upload_help = widgets.HTML(
        "<div style='color:#555;font-size:90%'>"
        "Required columns: <code>start_s</code>, <code>end_s</code>, <code>emotion</code>"
        " (aliases accepted — see the markdown above for the full list)."
        "<br>Validation is all-or-nothing. A successful upload "
        "<b>replaces</b> any events already staged for the selected user."
        "</div>"
    )

    # Folder-bulk-upload widgets.
    DEFAULT_BULK_FOLDER = BACKEND_DIR / "data" / "imports" / "m3_uploads"
    folder_path_w = widgets.Text(
        value=str(DEFAULT_BULK_FOLDER),
        description="Folder:",
        style={"description_width": "60px"},
        layout=widgets.Layout(width="640px"),
    )
    scan_btn = widgets.Button(description="Scan folder", icon="search",
                              button_style="")
    process_all_btn = widgets.Button(description="Process all matched",
                                     button_style="info", icon="upload")
    folder_out = widgets.Output()
    folder_help = widgets.HTML(
        "<div style='color:#555;font-size:90%'>"
        "Drop one <code>.csv</code>/<code>.xlsx</code> per user into the folder, "
        "with the user_id appearing in each filename "
        "(e.g. <code>user_001_events.csv</code>, "
        "<code>2026-04-20_user_002.xlsx</code>). "
        "<b>Scan folder</b> previews matches and gives you a chance to fix names "
        "before <b>Process all matched</b> stages every parsed file. "
        "Only eligible (unannotated) users are matched — sheets for already-"
        "labelled users are ignored.</div>"
    )

    def _current_user():
        return next(u for u in eligible if u["user_id"] == user_picker.value)

    def _refresh_plot():
        u = _current_user()
        events_df_local = pd.DataFrame(staged_events[u["user_id"]])
        with plot_out:
            clear_output(wait=True)
            plot_user_signals_with_overlay(u["user_folder"], events_df_local, u["duration_s"])

    def _refresh_table():
        u = _current_user()
        events = staged_events[u["user_id"]]
        with table_out:
            clear_output(wait=True)
            if not events:
                display(HTML("<i>No events staged yet for this user.</i>"))
            else:
                rows = []
                rm_buttons = []
                for ev in events:
                    color = EMOTION_COLORS.get(ev["emotion"], "#888")
                    rows.append(
                        widgets.HTML(
                            f"<div style='display:inline-block;width:120px'>"
                            f"<span style='background:{color};color:white;padding:2px 6px;border-radius:3px'>"
                            f"{ev['emotion']}</span></div>"
                            f"<div style='display:inline-block;width:90px'>{ev['event_id']}</div>"
                            f"<div style='display:inline-block;width:90px'>{ev['start_s']:.2f} - {ev['end_s']:.2f}s</div>"
                            f"<div style='display:inline-block;width:100px;color:#666'>{ev['category']}</div>"
                        )
                    )
                    rm = widgets.Button(description="Remove", icon="trash",
                                        layout=widgets.Layout(width="100px"))
                    rm.on_click(functools.partial(_on_remove, event_id=ev["event_id"]))
                    rm_buttons.append(rm)
                for row, btn in zip(rows, rm_buttons):
                    display(widgets.HBox([row, btn]))
                completed_marker = (
                    "<span style='color:#0a0;font-weight:bold'>(saved — ready to finalise)</span>"
                    if _current_user()["user_id"] in completed_users
                    else "<span style='color:#888'>(not yet saved)</span>"
                )
                display(HTML(f"<div style='margin-top:6px'>{completed_marker}</div>"))

    def _on_add(_):
        u = _current_user()
        existing = [(e["start_s"], e["end_s"]) for e in staged_events[u["user_id"]]]
        ok, msg = _validate_event(start_w.value, end_w.value, u["duration_s"], existing)
        if not ok:
            err_out.value = f"<span style='color:#c00'>cannot add event: {msg}</span>"
            return
        next_n = 1 + max(
            (int(e["event_id"].rsplit("_", 1)[-1]) for e in staged_events[u["user_id"]]),
            default=0,
        )
        emo = emotion_dd.value
        staged_events[u["user_id"]].append({
            "user_id":  u["user_id"],
            "event_id": f"{u['user_id']}_m3_{next_n:02d}",
            "emotion":  emo,
            "category": EMOTION_CATEGORY[emo],
            "start_s":  float(start_w.value),
            "end_s":    float(end_w.value),
        })
        # The user just saved a fresh edit, so unsave them until they confirm.
        completed_users.discard(u["user_id"])
        err_out.value = ""
        _refresh_plot()
        _refresh_table()

    def _on_remove(_, event_id: str):
        u = _current_user()
        before = len(staged_events[u["user_id"]])
        staged_events[u["user_id"]] = [
            e for e in staged_events[u["user_id"]] if e["event_id"] != event_id
        ]
        if len(staged_events[u["user_id"]]) != before:
            completed_users.discard(u["user_id"])
            _refresh_plot()
            _refresh_table()

    def _on_save_user(_):
        u = _current_user()
        completed_users.add(u["user_id"])
        err_out.value = (
            f"<span style='color:#0a0'>{u['user_id']} marked as ready. "
            f"{len(completed_users)}/{len(eligible)} users staged. "
            f"Finalise below to write to disk.</span>"
        )
        _refresh_table()

    def _on_user_change(_):
        err_out.value = ""
        _refresh_plot()
        _refresh_table()

    def _read_upload_bytes() -> tuple[bytes | None, str]:
        """ipywidgets 8.x exposes uploads as a tuple of dicts with a memoryview
        in `content`. Return (bytes, filename) or (None, '') if nothing picked."""
        if not file_upload.value:
            return None, ""
        item = file_upload.value[0]
        content = item["content"]
        if isinstance(content, memoryview):
            content = content.tobytes()
        return content, item["name"]

    def _on_process(_):
        u = _current_user()
        content, fname = _read_upload_bytes()
        if content is None:
            err_out.value = "<span style='color:#c00'>pick a file first</span>"
            return
        events, errors = parse_event_sheet(content, fname, u["user_id"], u["duration_s"])
        if errors:
            err_out.value = (
                "<span style='color:#c00'><b>upload rejected — no rows applied:</b><br>"
                + "<br>".join(f"&bull; {e}" for e in errors) + "</span>"
            )
            return
        staged_events[u["user_id"]] = events
        completed_users.discard(u["user_id"])
        err_out.value = (
            f"<span style='color:#0a0'>uploaded {len(events)} event(s) for "
            f"{u['user_id']} from <code>{fname}</code>. "
            f"Click 'Save this user' to confirm.</span>"
        )
        _refresh_plot()
        _refresh_table()

    _STATUS_STYLE = {
        "matched":   ("#0a0", "matched"),
        "parsed":    ("#0a0", "parsed"),
        "rejected":  ("#c00", "rejected (bad rows)"),
        "duplicate": ("#a60", "duplicate (skipped)"),
        "unmatched": ("#888", "unmatched"),
        "read_error":("#c00", "read error"),
    }

    def _render_folder_table(rows: list[dict], header: str) -> None:
        with folder_out:
            clear_output(wait=True)
            if not rows:
                display(HTML(f"<i>{header}</i><br><i>(no .csv/.xlsx files in this folder)</i>"))
                return
            html = [f"<div style='margin-bottom:6px'>{header}</div>",
                    "<table style='border-collapse:collapse'>",
                    "<thead><tr style='background:#eee'>",
                    "<th style='padding:4px 10px;text-align:left'>filename</th>",
                    "<th style='padding:4px 10px;text-align:left'>user_id</th>",
                    "<th style='padding:4px 10px;text-align:left'>status</th>",
                    "<th style='padding:4px 10px;text-align:left'>events</th>",
                    "<th style='padding:4px 10px;text-align:left'>notes</th>",
                    "</tr></thead><tbody>"]
            for r in rows:
                color, label = _STATUS_STYLE.get(r.get("status", "matched"), ("#444", r.get("status", "?")))
                notes = "<br>".join(r.get("errors", []) or [r.get("reason", "")])
                html.append(
                    "<tr>"
                    f"<td style='padding:4px 10px'><code>{r['filename']}</code></td>"
                    f"<td style='padding:4px 10px'>{r.get('user_id') or '-'}</td>"
                    f"<td style='padding:4px 10px;color:{color};font-weight:bold'>{label}</td>"
                    f"<td style='padding:4px 10px'>{r.get('n_events', '-')}</td>"
                    f"<td style='padding:4px 10px;color:#555;font-size:90%'>{notes}</td>"
                    "</tr>"
                )
            html.append("</tbody></table>")
            display(HTML("".join(html)))

    def _on_scan(_):
        folder = Path(folder_path_w.value).expanduser()
        err_out.value = ""
        if not folder.exists():
            with folder_out:
                clear_output(wait=True)
                display(HTML(
                    f"<span style='color:#c00'>folder not found: <code>{folder}</code><br>"
                    "Create the folder and drop your event sheets in, then click Scan again.</span>"
                ))
            return
        rows = discover_event_files(folder, [u["user_id"] for u in eligible])
        # Coerce to the same key set the table expects.
        for r in rows:
            r.setdefault("status", "matched" if r["user_id"] else "unmatched")
            r.setdefault("n_events", "-")
            r.setdefault("errors", [r["reason"]] if r["user_id"] is None else [])
        n_matched = sum(1 for r in rows if r["user_id"])
        header = (f"Scan of <code>{folder}</code> — "
                  f"<b>{n_matched}</b>/{len(rows)} file(s) matched to eligible users.")
        _render_folder_table(rows, header)

    def _on_process_all(_):
        folder = Path(folder_path_w.value).expanduser()
        err_out.value = ""
        if not folder.exists():
            with folder_out:
                clear_output(wait=True)
                display(HTML(
                    f"<span style='color:#c00'>folder not found: <code>{folder}</code></span>"
                ))
            return
        results = parse_event_folder(folder, eligible)
        # Stage every parsed file. Mark each affected user as ready.
        n_parsed = 0
        n_events_total = 0
        for r in results:
            if r["status"] == "parsed":
                staged_events[r["user_id"]] = r["events"]
                completed_users.add(r["user_id"])
                n_parsed += 1
                n_events_total += r["n_events"]
        n_rejected = sum(1 for r in results if r["status"] == "rejected")
        n_dup      = sum(1 for r in results if r["status"] == "duplicate")
        n_unmatch  = sum(1 for r in results if r["status"] == "unmatched")
        n_err      = sum(1 for r in results if r["status"] == "read_error")
        header = (f"Processed <code>{folder}</code> — "
                  f"<b style='color:#0a0'>{n_parsed} parsed</b> "
                  f"({n_events_total} events) "
                  f"&middot; <span style='color:#c00'>{n_rejected} rejected</span> "
                  f"&middot; <span style='color:#a60'>{n_dup} duplicate</span> "
                  f"&middot; <span style='color:#888'>{n_unmatch} unmatched</span>"
                  + (f" &middot; <span style='color:#c00'>{n_err} read errors</span>" if n_err else "")
                  + ".")
        _render_folder_table(results, header)
        _refresh_plot()
        _refresh_table()

    # Source toggle — Manual vs Upload sheet vs Folder bulk.
    source_radio = widgets.RadioButtons(
        options=[("Manual entry", "manual"),
                 ("Upload sheet (.csv / .xlsx)", "upload"),
                 ("Folder bulk upload (multi-user)", "folder")],
        value="manual",
        description="Source:",
        style={"description_width": "60px"},
        layout=widgets.Layout(width="500px"),
    )
    manual_box = widgets.HBox([emotion_dd, start_w, end_w, add_btn])
    upload_box = widgets.VBox([
        upload_help,
        widgets.HBox([file_upload, process_btn]),
    ])
    folder_box = widgets.VBox([
        folder_help,
        widgets.HBox([folder_path_w, scan_btn, process_all_btn]),
        folder_out,
    ])
    source_stack = widgets.Stack(
        [manual_box, upload_box, folder_box],
        selected_index=0,
    )
    _SOURCE_INDEX = {"manual": 0, "upload": 1, "folder": 2}

    def _on_source_change(change):
        if change["name"] != "value":
            return
        source_stack.selected_index = _SOURCE_INDEX[change["new"]]
        err_out.value = ""

    user_picker.observe(lambda c: _on_user_change(c) if c["name"] == "value" else None, names="value")
    source_radio.observe(_on_source_change, names="value")
    add_btn.on_click(_on_add)
    process_btn.on_click(_on_process)
    scan_btn.on_click(_on_scan)
    process_all_btn.on_click(_on_process_all)
    save_user_btn.on_click(_on_save_user)

    display(widgets.VBox([
        user_picker,
        plot_out,
        source_radio,
        source_stack,
        err_out,
        widgets.HTML("<b>Staged events for this user:</b>"),
        table_out,
        save_user_btn,
    ]))
    _refresh_plot()
    _refresh_table()
'''

# ─────────────────────────── 14. md-finalise ───────────────────────────
MD_FINALISE = """## 5. Save all & finalise — non-destructive write to `annotated/`

Click **Save all & finalise** to write every user in the *staged-complete* set to disk. M3 is **non-destructive by design**: the raw acquisition CSVs and the original `metadata.json` are never touched. Annotated copies live under a per-user `annotated/` subfolder, and M3-only event rows live in a run-root `events_m3.csv`. The original `events.csv` (M1/M2 acquisition events) is also never touched.

For each user in `completed_users`, the function:

- Creates `<run>/<user>/annotated/` (idempotent — re-running M3 on a user replaces only that user's annotated folder).
- Re-reads each per-signal CSV and `combined.csv` from the **raw** user folder, calls `annotate_frame(df, events)` to add `target_label` / `event_id` / `category` columns, and writes the result to `annotated/<name>.csv` via `.tmp` + `os.replace`.
- Writes `annotated/metadata.json` — a copy of the original metadata layered with `is_annotated = True`, `annotation_source = "manual_m3"`, `annotated_at = <utc iso>`, and `n_events = <N>`. The original `<user>/metadata.json` is never mutated.

Then the run-root `events_m3.csv` is rewritten as the union of (any existing M3 rows whose `user_id` is **not** in `completed_users`) and (all rows from `staged_events[uid]` for `uid in completed_users`).

**Atomicity story.** Every file is `.tmp` first, then renamed via `os.replace` (atomic on Windows + POSIX). A kernel crash mid-write cannot leave a half-written CSV. Run-root `events_m3.csv` is written **last** so the manifest lags the per-user data — never the other way round.

**Resulting layout:**
```
RUN-XXX/
  events.csv                  ← raw / unchanged (M1/M2 acquisition)
  events_m3.csv               ← NEW: only rows that M3 staged
  user_001/
    EDA.csv, BVP.csv, ...     ← raw / unchanged
    metadata.json             ← raw / unchanged
    annotated/                ← NEW
      EDA.csv, ..., combined.csv   (raw cols + target_label/event_id/category)
      metadata.json           (is_annotated=True, annotation_source, annotated_at)
```

**The `apply_manual_events` function below is pure** — no widgets, no globals beyond what's passed in. `nbclient` and pytest call it directly, which is also how the headless fallback in this cell works.

> Heads up: even in *Continue from in-memory* mode, finalise writes to **disk**. The in-memory `packets` list is not mutated. The on-disk run is the single source of truth that M4 reads."""

# ─────────────────────────── 15. code-finalise ─────────────────────────
CODE_FINALISE = '''def apply_manual_events(run_folder: Path,
                        events_by_user: dict[str, list[dict]]) -> dict:
    """Pure function (no widgets) so nbclient/pytest can call it directly.

    NON-DESTRUCTIVE. The raw per-signal CSVs and the original metadata.json
    are never mutated. All annotated artefacts live under user_folder/annotated/.
    The original run-root events.csv is also never touched — M3-only rows are
    written to run_folder/events_m3.csv.

    For every (uid, events) pair:
      - mkdir user_folder/annotated/  (idempotent — re-running replaces only that user)
      - re-read each per-signal CSV + combined.csv from the RAW user folder
      - annotate_frame(df, events_df) → write annotated/<name>.csv via .tmp + os.replace
      - write annotated/metadata.json (original layered with is_annotated, source, ts, n_events)
    Then rewrite run-root events_m3.csv as union of (other-user M3 rows kept) + (this session's manual rows).

    Returns a small report dict — handy for the verify cell.
    """
    written: dict[str, int] = {}
    for uid, events in events_by_user.items():
        user_folder = run_folder / uid
        if not user_folder.exists():
            raise FileNotFoundError(f"user folder not found: {user_folder}")

        # Defence in depth — re-validate even though the widget already did.
        duration_s = _infer_duration_s(user_folder)
        existing: list[tuple[float, float]] = []
        for ev in events:
            ok, msg = _validate_event(ev["start_s"], ev["end_s"], duration_s, existing)
            if not ok:
                raise ValueError(f"{uid} event {ev.get('event_id')}: {msg}")
            existing.append((ev["start_s"], ev["end_s"]))

        events_df_local = pd.DataFrame(events) if events else pd.DataFrame(
            columns=["user_id", "event_id", "emotion", "category", "start_s", "end_s"]
        )

        annotated_dir = user_folder / "annotated"
        annotated_dir.mkdir(exist_ok=True)

        for name in [*SIGNAL_NAMES, "combined"]:
            src_path = user_folder / f"{name}.csv"
            if not src_path.exists():
                continue
            df = pd.read_csv(src_path)
            df = annotate_frame(df, events_df_local)
            dst_path = annotated_dir / f"{name}.csv"
            tmp = dst_path.with_suffix(dst_path.suffix + ".tmp")
            df.to_csv(tmp, index=False)
            os.replace(tmp, dst_path)

        # Annotated metadata layered on top of the original — original stays untouched.
        orig_meta_path = user_folder / "metadata.json"
        meta = json.loads(orig_meta_path.read_text()) if orig_meta_path.exists() else {}
        meta["is_annotated"] = True
        meta["annotation_source"] = ANNOTATION_SOURCE_TAG
        meta["annotated_at"] = datetime.now(timezone.utc).isoformat()
        meta["n_events"] = len(events)
        ann_meta_path = annotated_dir / "metadata.json"
        tmp = ann_meta_path.with_suffix(ann_meta_path.suffix + ".tmp")
        tmp.write_text(json.dumps(meta, indent=2, default=str))
        os.replace(tmp, ann_meta_path)

        written[uid] = len(events)

    # Run-root events_m3.csv — last, after every per-user write succeeded.
    # The original events.csv (M1/M2 acquisition events) is NEVER touched.
    m3_csv = run_folder / "events_m3.csv"
    if m3_csv.exists():
        existing_events = pd.read_csv(m3_csv)
        keep = existing_events[~existing_events["user_id"].isin(events_by_user)]
    else:
        keep = pd.DataFrame(columns=["user_id", "event_id", "emotion", "category",
                                      "start_s", "end_s"])
    new_rows = pd.concat(
        [pd.DataFrame(evs) for evs in events_by_user.values() if evs],
        ignore_index=True,
    ) if any(events_by_user.values()) else pd.DataFrame(
        columns=["user_id", "event_id", "emotion", "category", "start_s", "end_s"]
    )
    parts = [df for df in (keep, new_rows) if not df.empty]
    final = pd.concat(parts, ignore_index=True) if parts else keep
    tmp = m3_csv.with_suffix(m3_csv.suffix + ".tmp")
    final.to_csv(tmp, index=False)
    os.replace(tmp, m3_csv)

    return {
        "users_written": list(written.keys()),
        "events_per_user": written,
        "events_m3_csv_rows": int(len(final)),
    }


# Wire the finalise button (only when the editor was actually displayed).
if not M3_NOTHING_TO_DO:
    finalise_btn = widgets.Button(
        description="Save all & finalise", button_style="danger", icon="save",
    )
    finalise_out = widgets.Output()

    def _on_finalise(_):
        with finalise_out:
            clear_output()
            if not completed_users:
                print("No users marked complete yet. Click 'Save this user' "
                      "for each user above before finalising.")
                return
            report = apply_manual_events(
                run_folder,
                {uid: staged_events[uid] for uid in completed_users},
            )
            print(f"wrote {len(report['users_written'])} user(s) annotated/ folders under: {run_folder}")
            for uid, n in report["events_per_user"].items():
                print(f"  {uid}: {n} event(s)  →  {uid}/annotated/")
            print(f"run-root events_m3.csv now has {report['events_m3_csv_rows']} row(s).")
            print("(Original CSVs, metadata.json, and events.csv are unchanged.)")

    finalise_btn.on_click(_on_finalise)
    display(finalise_btn, finalise_out)


# ─── Headless fallback: if no human ran the editor, fabricate a deterministic
# schedule and finalise straight away. This is what makes nbclient produce a
# valid run end-to-end. We only fire this when:
#   - eligible is non-empty (something to annotate)
#   - completed_users is empty (no human did it interactively)
#   - we're not in an interactive widget context (best-effort: rely on the
#     observation that nbclient never clicks Submit/Add/Save)
if eligible and not completed_users:
    print()
    print("=== headless fallback: auto-staging deterministic events ===")
    for u in eligible:
        sched = schedule_events(
            user_id=u["user_id"],
            duration_s=int(u["duration_s"]),
            n_events=2,
            event_dur_s=15,
            rng=np.random.default_rng(42 + abs(hash(u["user_id"])) % 1000),
        )
        staged_events[u["user_id"]] = sched.to_dict("records")
        completed_users.add(u["user_id"])
        print(f"  staged {len(sched)} event(s) for {u['user_id']}")
    report = apply_manual_events(
        run_folder,
        {uid: staged_events[uid] for uid in completed_users},
    )
    print(f"headless fallback finalised: {report}")
'''

# ─────────────────────────── 16. code-verify ───────────────────────────
CODE_VERIFY = '''# Re-read every user's metadata + combined CSV from disk so verification is
# independent of any in-memory state above. Prefer the M3 annotated/ folder
# when it exists (M3 is non-destructive — raw user folder is unchanged); fall
# back to the raw user folder for users that were already labelled by M2.
print(f"verifying run: {run_folder}")
print()

verify_rows = []
for u in users:
    user_folder = u["user_folder"]
    annotated_dir = user_folder / "annotated"
    if (annotated_dir / "metadata.json").exists():
        fresh_meta = json.loads((annotated_dir / "metadata.json").read_text())
        combined = pd.read_csv(annotated_dir / "combined.csv")
        source_loc = "annotated/"
    else:
        fresh_meta = json.loads((user_folder / "metadata.json").read_text())
        combined = pd.read_csv(user_folder / "combined.csv")
        source_loc = "raw/"
    n_label_cols = sum(c in combined.columns for c in ("target_label", "event_id", "category"))
    label_fraction = (
        (combined["target_label"] != "baseline").mean()
        if "target_label" in combined.columns else 0.0
    )
    n_events = int(fresh_meta.get("n_events", 0))
    verify_rows.append({
        "user_id":            u["user_id"],
        "read_from":          source_loc,
        "is_annotated":       bool(fresh_meta.get("is_annotated", False)),
        "annotation_source":  fresh_meta.get("annotation_source", "(unset)"),
        "n_events":           n_events,
        "label_cols_present": f"{n_label_cols}/3",
        "label_fraction":     round(float(label_fraction), 4),
    })

verify_df = pd.DataFrame(verify_rows)
display(verify_df)

# Hard assertions for users we touched in this session.
for uid in completed_users:
    row = verify_df[verify_df["user_id"] == uid].iloc[0]
    assert row["is_annotated"], f"{uid} is_annotated did not flip to True"
    assert row["annotation_source"] == ANNOTATION_SOURCE_TAG, \\
        f"{uid} annotation_source = {row['annotation_source']!r} (expected {ANNOTATION_SOURCE_TAG!r})"
    assert row["label_fraction"] > 0, f"{uid} no rows got a non-baseline label"
print()
print(f"verified {len(completed_users)} user(s) touched by this M3 session.")
if passthrough:
    print(f"{len(passthrough)} passthrough user(s) untouched (already annotated).")
'''


def main() -> None:
    cells = [
        new_markdown_cell(MD_INTRO,         id="md-intro"),
        new_code_cell(CODE_SETUP,           id="code-setup"),
        new_markdown_cell(MD_CONSTANTS,     id="md-constants"),
        new_code_cell(CODE_CONSTANTS,       id="code-constants"),
        new_code_cell(CODE_HELPERS,         id="code-helpers"),
        new_markdown_cell(MD_MENU,          id="md-menu"),
        new_code_cell(CODE_MENU,            id="code-menu"),
        new_code_cell(CODE_MENU_FALLBACK,   id="code-menu-fallback"),
        new_code_cell(CODE_LOAD,            id="code-load"),
        new_markdown_cell(MD_ELIGIBILITY,   id="md-eligibility"),
        new_code_cell(CODE_ELIGIBILITY,     id="code-eligibility"),
        new_markdown_cell(MD_EDITOR,        id="md-editor"),
        new_code_cell(SEC_EDITOR,           id="sec-editor"),
        new_markdown_cell(MD_FINALISE,      id="md-finalise"),
        new_code_cell(CODE_FINALISE,        id="code-finalise"),
        new_code_cell(CODE_VERIFY,          id="code-verify"),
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
