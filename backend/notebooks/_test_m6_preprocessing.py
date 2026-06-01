"""End-to-end smoke test for M6 signal preprocessing.

Builds a corrupted fixture by cloning a real annotated 2-user run
(RUN-20260421-091948-0001) into RUN-20260421-TEST-M6FIX and injecting
synthetic corruption into the per-signal CSVs (M2 emits clean signals,
so without this step the cleaning branches never fire):

  - 3 NaN gaps (1 s, 5 s, 15 s) into EDA.csv
  - 5 spike outliers (10x the local MAD) into BVP.csv
  - 1 saturated sample (ACC_X_g = 4.0) into ACC.csv
  - 2 ectopic beats (IBI_ms = 250 and 1700) into IBI.csv

Then runs the notebook headlessly with a test override pinning the
run-id + toggles, and asserts the on-disk contract documented in the
M6 plan:

  - preprocessed/{EDA,BVP,IBI,ST,ACC,RR,combined}.csv all exist + non-empty
  - metadata.json has source_tag == "m6_v1" and a qc block per signal
  - regenerated combined.csv has same row count as the source combined
  - qc_report.html is non-trivial (>20 KB, same threshold as the notebook)
  - tables/qc_summary.csv has one row per (user, signal)
  - tables/flagged_segments.csv has at least one row (corruption ensures it)
  - cleaning actually fired: the corrupted signals show non-zero n_masked
  - every figures/*.html is non-empty

Removed once integration tests live in backend/m6_preprocessing/tests/.
"""
from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell

NB_PATH = Path(__file__).parent / "06_M6_preprocessing.ipynb"
EXPECTED_SIGNALS = ["EDA", "BVP", "IBI", "ST", "ACC", "RR"]


def _build_fixture(src_run: Path, dst_run: Path) -> None:
    """Clone an annotated 2-user run into a throwaway fixture folder.

    Strips any pre-existing preprocessed/ subfolder per user so the test
    run writes a fresh overlay.
    """
    if dst_run.exists():
        shutil.rmtree(dst_run)
    shutil.copytree(src_run, dst_run)
    for user_dir in dst_run.iterdir():
        if not user_dir.is_dir() or not user_dir.name.startswith("user_"):
            continue
        pp = user_dir / "preprocessed"
        if pp.exists():
            shutil.rmtree(pp)


def _inject_eda_gaps(csv_path: Path, rate_hz: int = 4) -> None:
    """Punch 3 NaN gaps (1 s, 5 s, 15 s) into EDA.csv at deterministic offsets."""
    df = pd.read_csv(csv_path)
    n = len(df)
    # Place gaps at 25%, 50%, 75% of the trace so they never overlap.
    gaps_s = [1, 5, 15]
    centres = [int(n * frac) for frac in (0.25, 0.50, 0.75)]
    for c, g_s in zip(centres, gaps_s):
        w = g_s * rate_hz
        lo = max(0, c - w // 2)
        hi = min(n, lo + w)
        df.loc[lo:hi - 1, "EDA_uS"] = np.nan
    df.to_csv(csv_path, index=False)


def _inject_bvp_spikes(csv_path: Path, n_spikes: int = 5) -> None:
    """Add 5 obvious spike outliers to BVP.csv (10x the local MAD above median)."""
    df = pd.read_csv(csv_path)
    rng = np.random.default_rng(0)
    col = "BVP_nT"
    vals = df[col].to_numpy(dtype=float)
    med = float(np.nanmedian(vals))
    mad = float(np.nanmedian(np.abs(vals - med)))
    # Scale factor well above Hampel k=3 so every spike is flagged.
    spike_mag = max(10.0 * 1.4826 * mad, 100.0)
    idx = rng.choice(np.arange(100, len(df) - 100), size=n_spikes, replace=False)
    for i in idx:
        df.loc[i, col] = med + spike_mag
    df.to_csv(csv_path, index=False)


def _inject_acc_saturation(csv_path: Path) -> None:
    """Push one ACC_X_g sample past the +/-4 g spec rail so the range mask fires."""
    df = pd.read_csv(csv_path)
    # Choose a mid-trace row so it's not trimmed by filter edge effects.
    # 4.5 g is clearly outside the [-4, 4] spec; 4.0 sits on the inclusive rail.
    df.loc[len(df) // 2, "ACC_X_g"] = 4.5
    df.to_csv(csv_path, index=False)


def _inject_ibi_ectopic(csv_path: Path) -> None:
    """Drop in 2 ectopic beats (one too-short, one too-long) inside the range.

    250 and 1700 ms are outside the 300-1500 ms spec range, so they are
    masked even before the ectopic filter; to exercise the ectopic branch
    proper we also add a beat that sits inside the range but is a >20%
    deviation from its neighbours.
    """
    df = pd.read_csv(csv_path)
    n = len(df)
    # Out-of-range beats -> masked by range check.
    df.loc[n // 4, "IBI_ms"] = 250.0
    df.loc[(3 * n) // 4, "IBI_ms"] = 1700.0
    # In-range but ectopic vs neighbours (rolling median(5) typically ~750 ms).
    mid = n // 2
    local_med = float(df["IBI_ms"].iloc[max(0, mid - 2): mid + 3].median())
    df.loc[mid, "IBI_ms"] = local_med * 1.5  # +50% -> ectopic
    df.to_csv(csv_path, index=False)


def _corrupt_user(user_dir: Path) -> None:
    _inject_eda_gaps(user_dir / "EDA.csv")
    _inject_bvp_spikes(user_dir / "BVP.csv")
    _inject_acc_saturation(user_dir / "ACC.csv")
    _inject_ibi_ectopic(user_dir / "IBI.csv")


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260421-091948-0001"
    dst = runs_root / "RUN-20260421-TEST-M6FIX"
    if not src.exists():
        raise SystemExit(
            f"source fixture run {src} missing; expected an annotated 2-user "
            "run generated by M2 --annotated. Regenerate before re-running."
        )
    _build_fixture(src, dst)
    user_dirs = sorted(
        p for p in dst.iterdir()
        if p.is_dir() and p.name.startswith("user_")
    )
    for ud in user_dirs:
        _corrupt_user(ud)
    print(f"reset + corrupted fixture: {dst.name} ({len(user_dirs)} users)")

    try:
        nb = nbformat.read(NB_PATH, as_version=4)

        override = f'''# === test override -- injected by _test_m6_preprocessing.py ===
M6_MODE = "run"
M6_RUN_ID = "{dst.name}"
M6_SEED = 42
M6_HAMPEL = True
M6_MOTION_G = MOTION_THRESHOLD_G
print(f"TEST OVERRIDE: running M6 on {{M6_RUN_ID}} seed={{M6_SEED}} "
      f"hampel={{M6_HAMPEL}} motion_g={{M6_MOTION_G}}")
'''
        after_menu = next(
            i for i, c in enumerate(nb.cells)
            if c.cell_type == "code" and c.id == "code-menu"
        ) + 1
        nb.cells.insert(after_menu, new_code_cell(override, id="code-test-override"))

        executed = NotebookClient(
            copy.deepcopy(nb), timeout=600,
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
                    text = o.text.strip()
                    if not text:
                        continue
                    lowered = text.lower()
                    if any(tok in lowered for tok in (
                        "futurewarning", "userwarning",
                        "deprecationwarning", "runtimewarning",
                    )):
                        continue
                    print(f"cell {i} ({c.id}) stderr: {text}")
                    bad = True
        if bad:
            raise SystemExit(1)

        # Echo notebook output for the key cells.
        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-test-override", "code-eligibility", "code-clean",
                "code-qc", "code-finalise", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip())

        # --- Disk re-checks --------------------------------------------------
        for user_dir in user_dirs:
            uid = user_dir.name
            out_dir = user_dir / "preprocessed"
            assert out_dir.exists(), f"no preprocessed/ under {user_dir}"

            # Every expected output file exists and is non-empty.
            for rel in ("EDA.csv", "BVP.csv", "IBI.csv", "ST.csv", "ACC.csv", "RR.csv",
                        "combined.csv", "metadata.json", "qc_report.html",
                        "tables/qc_summary.csv", "tables/flagged_segments.csv"):
                p = out_dir / rel
                assert p.exists(), f"missing: {p}"
                assert p.stat().st_size > 0, f"empty: {p}"

            # Manifest shape.
            manifest = json.loads((out_dir / "metadata.json").read_text())
            assert manifest["source_tag"] == "m6_v1", manifest
            assert manifest["source_run"] == dst.name, manifest
            assert "qc" in manifest, manifest
            qc = manifest["qc"]
            for sig in EXPECTED_SIGNALS:
                assert sig in qc, (sig, list(qc))

            # The corrupted signals must show non-zero mask counts.
            for sig in ("EDA", "BVP", "ACC", "IBI"):
                n_masked = int(qc[sig].get("n_masked", 0))
                assert n_masked > 0, (
                    f"{uid} {sig}: expected corruption to raise n_masked; got {qc[sig]}"
                )

            # EDA 15 s gap should show up as a dropout segment.
            segs = pd.read_csv(out_dir / "tables" / "flagged_segments.csv")
            assert len(segs) > 0, f"{uid}: no flagged segments recorded"
            eda_drops = segs[(segs["signal"] == "EDA") & (segs["reason"] == "dropout")]
            assert len(eda_drops) >= 1, (
                f"{uid}: expected an EDA dropout (15 s gap) in flagged_segments; "
                f"rows={len(segs)} signals={segs['signal'].unique().tolist()}"
            )

            # Report size (same threshold as code-verify in the notebook).
            rpt = out_dir / "qc_report.html"
            assert rpt.stat().st_size > 20_000, (
                f"{uid}: qc_report.html too small: {rpt.stat().st_size} bytes"
            )

            # qc_summary.csv has one row per signal.
            qcs = pd.read_csv(out_dir / "tables" / "qc_summary.csv")
            assert len(qcs) == len(EXPECTED_SIGNALS), (uid, len(qcs))

            # Regenerated combined preserves source row count.
            src_rows = len(pd.read_csv(user_dir / "combined.csv"))
            out_rows = len(pd.read_csv(out_dir / "combined.csv"))
            assert out_rows == src_rows, (uid, src_rows, out_rows)

            # figures/*.html all non-empty.
            fig_dir = out_dir / "figures"
            figs = sorted(fig_dir.glob("*.html"))
            assert figs, f"{uid}: no figures in {fig_dir}"
            for fp in figs:
                assert fp.stat().st_size > 0, fp

            print(
                f"{uid}: {len(figs)} figures, report "
                f"{rpt.stat().st_size // 1024} KB, segments rows={len(segs)}"
            )

        print("\nALL CHECKS PASSED")
    finally:
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
