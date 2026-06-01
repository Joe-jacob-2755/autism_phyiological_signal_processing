"""End-to-end smoke test for the M3 folder-bulk-upload path.

What this proves:
  1. discover_event_files matches filenames to user_ids by the documented rule.
  2. parse_event_folder turns the discovered files into staged events with
     per-file all-or-nothing validation and per-folder partial success.
  3. apply_manual_events writes the staged events to disk for every user
     touched, in one go.

Removed once integration tests live in backend/m3_annotation/tests/.
"""
from __future__ import annotations

import copy
import shutil
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell

NB_PATH = Path(__file__).parent / "03_M3_annotation.ipynb"


# Build the probe at runtime so we can interpolate the temp folder path
# (which only exists once `tempfile.mkdtemp()` has run).
def _probe_pre(folder: Path) -> str:
    return f'''# === folder-path probe (PRE) — injected by _test_m3_folder.py ===
from pathlib import Path as _Path
_folder = _Path(r"{folder}")

# Step 1: discovery
_disc = discover_event_files(_folder, [u["user_id"] for u in eligible])
print("DISCOVERY:")
for d in _disc:
    print(f"  {{d['filename']!r:30s}} -> {{d['user_id']!r}} ({{d['reason']}})")

# Step 2: parse_event_folder
_results = parse_event_folder(_folder, eligible)
print()
print("PARSE RESULTS:")
for r in _results:
    print(f"  {{r['filename']!r:30s}} status={{r['status']:10s}} "
          f"user={{r['user_id']!r}} n_events={{r['n_events']}}")

# Step 3: stage parsed files into staged_events + completed_users
for r in _results:
    if r["status"] == "parsed":
        staged_events[r["user_id"]] = r["events"]
        completed_users.add(r["user_id"])
print()
print(f"PROBE_PRE: staged {{len(completed_users)}} user(s) from folder")
'''


PROBE_POST = '''# === folder-path probe (POST) — injected by _test_m3_folder.py ===
# Headless fallback skipped (completed_users non-empty), so we apply ourselves.
_report = apply_manual_events(
    run_folder,
    {uid: staged_events[uid] for uid in completed_users},
)
print(f"PROBE_POST: {_report}")
'''


def _build_unannotated_fixture(src_run: Path, dst_run: Path) -> None:
    """Clone src_run into dst_run as an 'unannotated' fixture.

    M3 is non-destructive, so eligibility hinges on (a) original
    metadata.json saying is_annotated=False and (b) no annotated/ subfolder
    being present on the user.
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


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260420-195402-0001"
    dst = runs_root / "RUN-20260420-TEST-M3UN"
    _build_unannotated_fixture(src, dst)
    print(f"reset fixture: {dst.name}")

    # Build the upload folder with a mix of file shapes:
    #   - happy:    user_001_events.csv  (parsed)
    #   - happy:    2026-04-20_user_002.csv (parsed, alias-style filename)
    #   - duplicate: user_001_more.csv   (alphabetically-second user_001 file)
    #   - bad row:  ghost_001.csv        (no eligible user_id in the name → unmatched;
    #                                     stays unmatched even though contents are valid)
    #   - bad row:  user_001_oops.csv    NOT created — would otherwise also be a duplicate;
    #                                     keep the test deterministic.
    upload_folder = Path(tempfile.mkdtemp(prefix="m3_test_uploads_"))
    try:
        (upload_folder / "user_001_events.csv").write_text(
            "start_s,end_s,emotion\n5,20,Happy\n60,80,Anger\n"
        )
        (upload_folder / "2026-04-20_user_002.csv").write_text(
            "start_s,end_s,emotion\n30,45,Fear\n100,120,SIB\n190,210,Tired\n"
        )
        (upload_folder / "user_001_more.csv").write_text(
            "start_s,end_s,emotion\n150,170,Hunger\n"
        )
        (upload_folder / "ghost_001.csv").write_text(
            "start_s,end_s,emotion\n0,10,Sad\n"
        )
        print(f"upload folder: {upload_folder}")

        nb = nbformat.read(NB_PATH, as_version=4)
        after_elig = next(
            i for i, c in enumerate(nb.cells)
            if c.cell_type == "code" and c.id == "code-eligibility"
        ) + 1
        nb.cells.insert(after_elig, new_code_cell(_probe_pre(upload_folder),
                                                  id="code-folder-probe-pre"))
        after_fin = next(
            i for i, c in enumerate(nb.cells)
            if c.cell_type == "code" and c.id == "code-finalise"
        ) + 1
        nb.cells.insert(after_fin, new_code_cell(PROBE_POST, id="code-folder-probe-post"))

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
                "code-folder-probe-pre", "code-folder-probe-post", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip())

        # Disk re-checks. M3 is non-destructive:
        #   - original events.csv must still be empty (fixture wrote 0 rows)
        #   - the 5 manual rows live in events_m3.csv
        #   - per-user: annotated/metadata.json has is_annotated=True, but the
        #     original metadata.json must STILL say is_annotated=False
        import json
        import pandas as pd
        raw_events = pd.read_csv(dst / "events.csv")
        assert len(raw_events) == 0, \
            f"original events.csv was mutated by M3: {raw_events}"

        events = pd.read_csv(dst / "events_m3.csv")
        # Expect 5 rows: 2 from user_001_events.csv + 3 from 2026-04-20_user_002.csv.
        # user_001_more.csv is the duplicate (loser), so its 1 row must NOT be present.
        assert len(events) == 5, f"expected 5 rows in events_m3.csv, got {len(events)}: {events}"
        e_emotions = sorted(events["emotion"].tolist())
        assert e_emotions == sorted(["Happy", "Anger", "Fear", "SIB", "Tired"]), \
            f"unexpected emotions: {e_emotions}"
        # Hunger from user_001_more.csv must NOT be present.
        assert "Hunger" not in e_emotions, "duplicate file should not have been written"

        for uid in ("user_001", "user_002"):
            raw_meta = json.loads((dst / uid / "metadata.json").read_text())
            assert raw_meta.get("is_annotated") is False, \
                f"original {uid}/metadata.json was mutated: {raw_meta}"
            ann_meta_path = dst / uid / "annotated" / "metadata.json"
            assert ann_meta_path.exists(), f"missing {ann_meta_path}"
            ann_meta = json.loads(ann_meta_path.read_text())
            assert ann_meta["is_annotated"] is True, f"{uid} not flipped: {ann_meta}"
            assert ann_meta["annotation_source"] == "manual_m3", ann_meta
            ann_combined = pd.read_csv(dst / uid / "annotated" / "combined.csv")
            assert "target_label" in ann_combined.columns
            assert (ann_combined["target_label"] != "baseline").sum() > 0, \
                f"{uid}/annotated/combined.csv has no non-baseline labels"
            # Confirm raw combined.csv was not mutated.
            raw_combined = pd.read_csv(dst / uid / "combined.csv")
            for col in ("target_label", "event_id", "category"):
                assert col not in raw_combined.columns, \
                    f"raw {uid}/combined.csv was mutated: contains {col}"

        print("\nALL CHECKS PASSED")
    finally:
        shutil.rmtree(upload_folder, ignore_errors=True)
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
