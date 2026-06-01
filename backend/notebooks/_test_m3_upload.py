"""End-to-end smoke test for the M3 sheet-upload path.

Builds a self-contained unannotated fixture (clones a real run, strips its
labels and any pre-existing annotated/ subfolders), then runs the notebook
headlessly with two injected probe cells:
  - PROBE_PRE  (after code-eligibility): builds a synthetic CSV in-memory
    (the same shape an ipywidgets FileUpload would deliver), calls
    parse_event_sheet on it, asserts no validation errors, and stages the
    parsed events for one user. Marks the user as completed so the headless
    fallback in code-finalise skips that user.
  - PROBE_POST (after code-finalise): the headless fallback only fires when
    completed_users is empty; PROBE_PRE made it non-empty, so finalise didn't
    auto-write. Call apply_manual_events directly for the upload-staged user.

After execution, asserts (a) M3 created annotated/ for the staged user with
is_annotated=True, (b) the original metadata.json + raw CSVs were NOT
mutated, (c) events_m3.csv has the 3 upload rows, (d) the original
events.csv is unchanged.

Removed once integration tests live in backend/m3_annotation/tests/.
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell

NB_PATH = Path(__file__).parent / "03_M3_annotation.ipynb"


def _build_unannotated_fixture(src_run: Path, dst_run: Path) -> None:
    """Clone src_run into dst_run as an 'unannotated' fixture.

    M3 is non-destructive, so we only need to make sure each user looks
    eligible to it: original metadata.json must say is_annotated=False, and
    any pre-existing annotated/ subfolder must be removed.
    """
    import json
    import pandas as pd
    if dst_run.exists():
        shutil.rmtree(dst_run)
    shutil.copytree(src_run, dst_run)
    LBL = ["target_label", "event_id", "category"]
    for ud in sorted(dst_run.glob("user_*")):
        for csv in ud.glob("*.csv"):
            df = pd.read_csv(csv)
            df = df.drop(columns=[c for c in LBL if c in df.columns])
            df.to_csv(csv, index=False)
        mp = ud / "metadata.json"
        if mp.exists():
            m = json.loads(mp.read_text())
            m["is_annotated"] = False
            m.pop("annotation_source", None)
            m.pop("annotated_at", None)
            m["n_events"] = 0
            mp.write_text(json.dumps(m, indent=2))
        ann = ud / "annotated"
        if ann.exists():
            shutil.rmtree(ann)
    ep = dst_run / "events.csv"
    if ep.exists():
        pd.DataFrame(columns=[
            "user_id", "event_id", "start_s", "end_s",
            "duration_s", "emotion", "category",
        ]).to_csv(ep, index=False)
    m3p = dst_run / "events_m3.csv"
    if m3p.exists():
        m3p.unlink()

PROBE_PRE = '''# === upload-path probe (PRE) — injected by _test_m3_upload.py ===
_csv = (
    b"start_s,end_s,emotion\\n"
    b"5,20,Happy\\n"
    b"60,80,Anger\\n"
    b"150,170,SIB\\n"
)
_uid = next(iter(staged_events))
_dur = next(u["duration_s"] for u in eligible if u["user_id"] == _uid)
_evs, _errs = parse_event_sheet(_csv, "probe.csv", _uid, _dur)
assert not _errs, f"probe parse errors: {_errs}"
assert len(_evs) == 3, f"probe expected 3 events, got {len(_evs)}"
staged_events[_uid] = _evs
completed_users.add(_uid)  # blocks headless fallback from overwriting
print(f"PROBE_PRE: staged {len(_evs)} upload events for {_uid}, marked complete")
'''

PROBE_POST = '''# === upload-path probe (POST) — injected by _test_m3_upload.py ===
# The fallback in code-finalise only fires when completed_users is empty.
# PROBE_PRE made it non-empty (so the fallback skipped), so we must call
# apply_manual_events ourselves for the upload-staged user.
_report = apply_manual_events(
    run_folder,
    {uid: staged_events[uid] for uid in completed_users},
)
print(f"PROBE_POST: applied {_report}")
'''


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260420-195402-0001"
    dst = runs_root / "RUN-20260420-TEST-M3UP"
    _build_unannotated_fixture(src, dst)
    print(f"reset fixture: {dst.name}")

    try:
        nb = nbformat.read(NB_PATH, as_version=4)

        # Find injection points by cell id.
        after_elig = next(
            i for i, c in enumerate(nb.cells)
            if c.cell_type == "code" and c.id == "code-eligibility"
        ) + 1
        nb.cells.insert(after_elig, new_code_cell(PROBE_PRE, id="code-probe-pre"))

        after_fin = next(
            i for i, c in enumerate(nb.cells)
            if c.cell_type == "code" and c.id == "code-finalise"
        ) + 1
        nb.cells.insert(after_fin, new_code_cell(PROBE_POST, id="code-probe-post"))

        executed = NotebookClient(
            copy.deepcopy(nb), timeout=240,
            kernel_name="python3", allow_errors=True,
        ).execute()

        bad = False
        for i, c in enumerate(executed.cells):
            if c.cell_type != "code":
                continue
            for o in c.outputs:
                if o.output_type == "error":
                    print(f"cell {i} ({c.id}): {o.ename}: {o.evalue}")
                    bad = True
                elif o.output_type == "stream" and o.name == "stderr":
                    print(f"cell {i} ({c.id}) stderr: {o.text.strip()}")
                    bad = True
        if bad:
            raise SystemExit(1)

        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-probe-pre", "code-finalise", "code-probe-post", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip())

        import json
        import pandas as pd
        target = dst

        # M3 is non-destructive: original events.csv must NOT have been touched
        # (fixture set it empty), and the M3 rows live in events_m3.csv.
        raw_events = pd.read_csv(target / "events.csv")
        assert len(raw_events) == 0, \
            f"original events.csv was mutated by M3 (expected empty): {raw_events}"

        m3_events = pd.read_csv(target / "events_m3.csv")
        print(f"\ndisk re-check: events_m3.csv has {len(m3_events)} row(s) "
              f"(events.csv unchanged with {len(raw_events)} row(s)).")
        assert sorted(m3_events["emotion"].tolist()) == sorted(["Happy", "Anger", "SIB"]), \
            f"upload-path events not in events_m3.csv: {m3_events.to_dict('records')}"

        # Per-user verification: annotated/ must exist for the staged user, AND
        # the original metadata.json must still say is_annotated=False.
        uid = m3_events["user_id"].iloc[0]
        raw_meta = json.loads((target / uid / "metadata.json").read_text())
        assert raw_meta.get("is_annotated") is False, \
            f"original metadata.json was mutated for {uid}: is_annotated={raw_meta.get('is_annotated')}"
        ann_meta_path = target / uid / "annotated" / "metadata.json"
        assert ann_meta_path.exists(), f"missing {ann_meta_path}"
        ann_meta = json.loads(ann_meta_path.read_text())
        assert ann_meta["is_annotated"] is True, ann_meta
        assert ann_meta["annotation_source"] == "manual_m3", ann_meta

        # And the annotated combined.csv must have target_label set on >0 rows.
        ann_combined = pd.read_csv(target / uid / "annotated" / "combined.csv")
        assert "target_label" in ann_combined.columns, ann_combined.columns.tolist()
        assert (ann_combined["target_label"] != "baseline").sum() > 0, \
            "no rows in annotated/combined.csv got a non-baseline label"

        # Confirm raw per-signal CSVs were NOT mutated (no label cols added).
        raw_combined = pd.read_csv(target / uid / "combined.csv")
        for col in ("target_label", "event_id", "category"):
            assert col not in raw_combined.columns, \
                f"raw {uid}/combined.csv was mutated: contains {col}"

        print("ALL CHECKS PASSED")
    finally:
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
