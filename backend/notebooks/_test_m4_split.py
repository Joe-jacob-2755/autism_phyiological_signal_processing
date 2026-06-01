"""End-to-end smoke test for M4 data splitting.

Builds a 6-user annotated fixture by cloning a real 2-user annotated run
(RUN-20260420-195402-0001) and duplicating its user folders to user_001 ..
user_006. Runs the notebook headlessly and asserts:

  - split folder created under <run>/splits/SPLIT-*
  - 7 global views (1 multimodal + 6 unimodal) each with train/val/test.csv
  - 42 per-user views (6 users * (1 multimodal + 6 unimodal)) each with
    train/val/test.csv
  - top-level manifest.json present with strategy, windowing, source_run
  - row conservation: sum(train + val + test rows) == sum(source rows)
    for the global multimodal view
  - scaffolded strategy='stratified' emits the documented warning
  - scaffolded windowing.enabled=True records 'scaffolded' in manifest

Removed once integration tests live in backend/m4_data_splitting/tests/.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import nbformat
import pandas as pd
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell

NB_PATH = Path(__file__).parent / "04_M4_data_splitting.ipynb"


def _build_6user_fixture(src_run: Path, dst_run: Path) -> None:
    """Clone a 2-user annotated run and duplicate to 6 users total.

    Assumes src_run has user_001 and user_002 folders with annotated/ subs.
    Copies user_001/annotated source into user_003 and user_005; copies
    user_002/annotated source into user_004 and user_006. All share the
    same underlying signal data (M4 doesn't care — it only partitions).
    """
    if dst_run.exists():
        shutil.rmtree(dst_run)
    dst_run.mkdir(parents=True)

    # Copy run-root files (events.csv etc).
    for item in src_run.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_run / item.name)

    src_user_dirs = sorted(p for p in src_run.iterdir()
                           if p.is_dir() and p.name.startswith("user_"))
    if len(src_user_dirs) < 2:
        raise RuntimeError(f"src_run needs >=2 user folders: {src_run}")
    # Round-robin between the two source users so the 6 dst users alternate.
    for i in range(1, 7):
        dst_uid = f"user_{i:03d}"
        src_dir = src_user_dirs[(i - 1) % len(src_user_dirs)]
        shutil.copytree(src_dir, dst_run / dst_uid)

    # Remove any events_m3.csv so the fixture is byte-clean.
    m3p = dst_run / "events_m3.csv"
    if m3p.exists():
        m3p.unlink()


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260420-195402-0001"
    dst = runs_root / "RUN-20260420-TEST-M4FIX"
    _build_6user_fixture(src, dst)
    print(f"reset fixture: {dst.name} (6 users)")

    try:
        nb = nbformat.read(NB_PATH, as_version=4)

        # Override the headless fallback's run_id pick so we're guaranteed
        # to run against the 6-user fixture (not whatever was most recent).
        override = f'''# === test override — injected by _test_m4_split.py ===
M4_MODE = "run"
M4_RUN_ID = "{dst.name}"
M4_GLOBAL_RATIOS   = (0.60, 0.20, 0.20)
M4_PER_USER_RATIOS = (0.60, 0.20, 0.20)
M4_SEED = 42
M4_STRATEGY = "random"
M4_WINDOW_CFG = WindowConfig(enabled=True, window_s=30.0,
                              stride_s=5.0, label_strategy="majority")
print(f"TEST OVERRIDE: running on {{M4_RUN_ID}} with windowing scaffold enabled")
'''
        after_menu = next(
            i for i, c in enumerate(nb.cells)
            if c.cell_type == "code" and c.id == "code-menu"
        ) + 1
        nb.cells.insert(after_menu, new_code_cell(override, id="code-test-override"))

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
                    for tb in o.get("traceback", []):
                        print(tb)
                    bad = True
                elif o.output_type == "stream" and o.name == "stderr":
                    # Expected UserWarning from apply_windowing scaffold;
                    # tolerate any line containing 'scaffolded'.
                    text = o.text.strip()
                    if "scaffolded" in text or "UserWarning" in text:
                        continue
                    print(f"cell {i} ({c.id}) stderr: {text}")
                    bad = True
        if bad:
            raise SystemExit(1)

        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-test-override", "code-eligibility", "code-global",
                "code-per-user", "code-finalise", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip())

        # Disk re-checks.
        splits_root = dst / "splits"
        split_dirs = sorted(splits_root.glob("SPLIT-*"))
        assert split_dirs, f"no SPLIT-* folder under {splits_root}"
        split_dir = split_dirs[-1]
        print(f"\nsplit_dir: {split_dir.name}")

        # Top-level manifest.
        top = json.loads((split_dir / "manifest.json").read_text())
        assert top["source_run"] == dst.name, top
        assert top["source_tag"] == "m4_v1", top
        assert top["global"]["strategy"] == "random", top
        assert top["windowing"]["enabled"] is True, top
        assert top["windowing"]["window_s"] == 30.0, top
        assert set(top["global"]["users"].keys()) == {"train", "val", "test"}, top
        assert len(top["eligible_users"]) == 6, top

        # Count global views: 1 multimodal + 6 unimodal.
        global_manifests = list((split_dir / "global").rglob("manifest.json"))
        assert len(global_manifests) == 7, \
            f"expected 7 global views, got {len(global_manifests)}"
        # Confirm each has train/val/test.csv.
        for mp in global_manifests:
            for phase in ("train", "val", "test"):
                assert (mp.parent / f"{phase}.csv").exists(), mp
        # Each global view manifest should have windowing=scaffolded per phase.
        for mp in global_manifests:
            vm = json.loads(mp.read_text())
            for phase in ("train", "val", "test"):
                ws = vm["phases"][phase]["windowing"]
                assert ws["status"] == "scaffolded", ws

        # Count per-user views: 6 users * (1 + 6) = 42.
        pu_manifests = list((split_dir / "per_user").rglob("manifest.json"))
        assert len(pu_manifests) == 42, \
            f"expected 42 per-user views, got {len(pu_manifests)}"
        for mp in pu_manifests:
            for phase in ("train", "val", "test"):
                assert (mp.parent / f"{phase}.csv").exists(), mp

        # Row conservation on global/multimodal.
        mm_m = json.loads((split_dir / "global" / "multimodal" / "manifest.json").read_text())
        rows_in_splits = sum(mm_m["phases"][p]["rows"] for p in ("train", "val", "test"))
        rows_in_source = 0
        for i in range(1, 7):
            uf = dst / f"user_{i:03d}"
            ann_c = uf / "annotated" / "combined.csv"
            raw_c = uf / "combined.csv"
            p = ann_c if ann_c.exists() else raw_c
            rows_in_source += len(pd.read_csv(p))
        assert rows_in_splits == rows_in_source, \
            f"row drift: splits={rows_in_splits} source={rows_in_source}"
        print(f"row conservation OK: {rows_in_splits} == {rows_in_source}")

        # By-user global split must be non-overlapping and cover all 6 users.
        train_uids = set(top["global"]["users"]["train"])
        val_uids   = set(top["global"]["users"]["val"])
        test_uids  = set(top["global"]["users"]["test"])
        assert len(train_uids) == 3 and len(val_uids) == 1 and len(test_uids) == 2 \
               or len(train_uids) + len(val_uids) + len(test_uids) == 6, \
            f"global user split uneven: {top['global']['users']}"
        assert train_uids.isdisjoint(val_uids) and train_uids.isdisjoint(test_uids) \
               and val_uids.isdisjoint(test_uids), top

        # Confirm that the stratified scaffold warns when requested (second
        # pass of the notebook with strategy='stratified').
        nb2 = nbformat.read(NB_PATH, as_version=4)
        override2 = override.replace('M4_STRATEGY = "random"',
                                     'M4_STRATEGY = "stratified"')
        after_menu2 = next(
            i for i, c in enumerate(nb2.cells)
            if c.cell_type == "code" and c.id == "code-menu"
        ) + 1
        nb2.cells.insert(after_menu2, new_code_cell(override2, id="code-test-override2"))
        executed2 = NotebookClient(
            copy.deepcopy(nb2), timeout=240,
            kernel_name="python3", allow_errors=True,
        ).execute()
        # Collect any stderr that mentions 'stratified' — we expect the warning.
        saw_strat_warning = False
        for c in executed2.cells:
            if c.cell_type != "code":
                continue
            for o in c.outputs:
                if o.output_type == "stream" and o.name == "stderr":
                    if "stratified" in o.text:
                        saw_strat_warning = True
        assert saw_strat_warning, "expected UserWarning about stratified scaffold"
        # And the second run's manifest records strategy='stratified'.
        split_dirs2 = sorted(splits_root.glob("SPLIT-*"))
        top2 = json.loads((split_dirs2[-1] / "manifest.json").read_text())
        assert top2["global"]["strategy"] == "stratified", top2

        print("\nALL CHECKS PASSED")
    finally:
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
