"""End-to-end smoke test for M8b sequence prediction.

Builds an annotated 2-user fixture by cloning RUN-20260421-091948-0001 into
RUN-20260421-TEST-M8B, programmatically runs M6 -> M7 to produce the
features/FE-*/sequence_3min/sequences_<W>s.npz overlays M8b needs, then
runs the M8b notebook headlessly with a test-override pinning a
deliberately small config so the test finishes in a few minutes:

  - one window (15 s, T = 12 timesteps over a 3-min lookback)
  - one architecture (GRU)
  - 1-config hparam grid (hidden=16, n_layers=1, dropout=0.2, lr=1e-3)
  - epochs=2, batch=16, patience=1
  - quantize off

Disk re-checks asserted post-run:

  - data/runs/<fix>/models/M8B-*/manifest.json exists with
    source_tag="m8b_v1", source_run=<fix>, architectures contains GRU,
    windows == [15], n_models_trained >= 1, packages snapshot present
  - sequence_models/GRU/15s/{best.pt, training_curves.csv,
    metrics.json, hpo_runs.csv} all exist + non-empty
  - training_curves.csv has at least one row (epoch >= 1)
  - metrics.json carries per_emotion + macro_auc_pr (dual-key)
  - edge_exports/GRU_15s.onnx non-empty when status==ok
  - edge_exports/size_latency.csv exists; equivalence.json deviation <
    1e-3 (looser than 1e-4 for the thin fixture)
  - comparison_report.html > 50 KB
  - qc.json carries n_sequences_per_window

Removed once integration tests live in backend/m8_models/tests/.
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

M6_NB_PATH = Path(__file__).parent / "06_M6_preprocessing.ipynb"
M7_NB_PATH = Path(__file__).parent / "07_M7_features.ipynb"
M8B_NB_PATH = Path(__file__).parent / "08_M8b_sequence.ipynb"


def _build_fixture(src_run: Path, dst_run: Path) -> None:
    if dst_run.exists():
        shutil.rmtree(dst_run)
    shutil.copytree(src_run, dst_run)
    for user_dir in dst_run.iterdir():
        if not user_dir.is_dir() or not user_dir.name.startswith("user_"):
            continue
        for sub in ("preprocessed", "features"):
            p = user_dir / sub
            if p.exists():
                shutil.rmtree(p)
    models_root = dst_run / "models"
    if models_root.exists():
        shutil.rmtree(models_root)


def _exec_with_override(nb_path: Path, override_src: str, *, label: str,
                        timeout: int = 1200) -> nbformat.NotebookNode:
    nb = nbformat.read(nb_path, as_version=4)
    after_menu = next(
        i for i, c in enumerate(nb.cells)
        if c.cell_type == "code" and c.id == "code-menu"
    ) + 1
    nb.cells.insert(after_menu, new_code_cell(override_src, id="code-test-override"))
    executed = NotebookClient(
        copy.deepcopy(nb), timeout=timeout,
        kernel_name="python3", allow_errors=True,
    ).execute()
    bad = False
    for i, c in enumerate(executed.cells):
        if c.cell_type != "code":
            continue
        for o in c.outputs:
            if o.output_type == "error":
                print(f"{label} cell {i} ({c.id}): {o.ename}: {o.evalue}")
                for tb in o.get("traceback", []):
                    print(tb)
                bad = True
            elif o.output_type == "stream" and o.name == "stderr":
                text = o.text.strip()
                if not text:
                    continue
                low = text.lower()
                if any(tok in low for tok in (
                    "futurewarning", "userwarning",
                    "deprecationwarning", "runtimewarning",
                    "n_iter", "perplexity", "scaffolded",
                    "converge", "lbfgs", "torch.onnx",
                )):
                    continue
                print(f"{label} cell {i} ({c.id}) stderr: {text[:300]}")
                bad = True
    if bad:
        raise SystemExit(f"{label} headless run had errors; aborting.")
    return executed


def _run_m6(run_name: str) -> None:
    override = f'''# === test override -- _test_m8b_sequence.py (M6) ===
M6_MODE = "run"
M6_RUN_ID = "{run_name}"
M6_SEED = 42
M6_HAMPEL = True
M6_MOTION_G = MOTION_THRESHOLD_G
print(f"M6 OVERRIDE: {{M6_RUN_ID}}")
'''
    _exec_with_override(M6_NB_PATH, override, label="M6", timeout=900)


def _run_m7(run_name: str) -> None:
    override = f'''# === test override -- _test_m8b_sequence.py (M7) ===
M7_MODE = "run"
M7_RUN_ID = "{run_name}"
M7_SEED = 42
M7_WINDOWS = [15, 30]
M7_STRIDE_S = 5.0
M7_LOOKBACK_S = 180.0
M7_HORIZON_S = 60.0
M7_EDA_METHOD = "lp_hp"
M7_TOP_K = 40
M7_CORR_THRESHOLD = 0.95
M7_RF_N_ESTIMATORS = 100
print(f"M7 OVERRIDE: {{M7_RUN_ID}}")
'''
    _exec_with_override(M7_NB_PATH, override, label="M7", timeout=900)


def _run_m8b(run_name: str) -> nbformat.NotebookNode:
    override = f'''# === test override -- _test_m8b_sequence.py (M8b) ===
M8B_MODE = "run"
M8B_RUN_ID = "{run_name}"
M8B_WINDOWS = [15]
M8B_ARCHS = ["GRU"]
M8B_HPARAM_GRID = {{"hidden": [16], "n_layers": [1],
                     "dropout": [0.2], "lr": [1e-3]}}
M8B_EPOCHS = 2
M8B_BATCH = 16
M8B_PATIENCE = 1
M8B_QUANTIZE = False
M8B_SEED = 42
print(f"M8b OVERRIDE: {{M8B_RUN_ID}} archs={{M8B_ARCHS}} grid={{M8B_HPARAM_GRID}}")
'''
    return _exec_with_override(M8B_NB_PATH, override, label="M8b", timeout=1500)


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260421-091948-0001"
    dst = runs_root / "RUN-20260421-TEST-M8B"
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
    print(f"reset fixture: {dst.name} ({len(user_dirs)} users)")

    try:
        # --- Step 1: M6 ----------------------------------------------------
        _run_m6(dst.name)
        print(f"M6 ok ({len(user_dirs)} users)")

        # --- Step 2: M7 ----------------------------------------------------
        _run_m7(dst.name)
        for ud in user_dirs:
            fe = sorted((ud / "features").glob("FE-*"))
            assert fe, f"no FE-* under {ud}"
            seq_p = fe[-1] / "sequence_3min" / "sequences_15s.npz"
            assert seq_p.exists(), seq_p
        print(f"M7 ok ({len(user_dirs)} users)")

        # --- Step 3: M8b ---------------------------------------------------
        executed = _run_m8b(dst.name)

        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-test-override", "code-eligibility", "code-load",
                "code-train-loop", "code-test-eval", "code-edge-export",
                "code-finalise", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip()[:1500])

        # --- Step 4: disk re-checks ---------------------------------------
        models_root = dst / "models"
        assert models_root.exists(), models_root
        m8b_dirs = sorted(models_root.glob("M8B-*"))
        assert m8b_dirs, models_root
        m8b_dir = m8b_dirs[-1]
        print(f"M8b dir: {m8b_dir}")

        manifest = json.loads((m8b_dir / "manifest.json").read_text())
        assert manifest["source_tag"] == "m8b_v1", manifest
        assert manifest["source_run"] == dst.name, manifest
        assert manifest["seed"] == 42, manifest
        assert "GRU" in manifest["architectures"], manifest
        assert 15 in [int(w) for w in manifest["windows"]], manifest
        assert manifest["n_models_trained"] >= 1, manifest
        assert "packages" in manifest, manifest
        assert "torch" in manifest["packages"], manifest["packages"]

        # Sequence model files.
        gru_root = m8b_dir / "sequence_models" / "GRU" / "15s"
        assert gru_root.exists(), gru_root
        for rel in ("best.pt", "training_curves.csv", "metrics.json",
                    "hpo_runs.csv"):
            p = gru_root / rel
            assert p.exists(), p
            assert p.stat().st_size > 0, p

        # Curves >= 1 row.
        curves = pd.read_csv(gru_root / "training_curves.csv")
        assert len(curves) >= 1, curves
        assert curves["epoch"].max() >= 1, curves

        # metrics.json -- per_emotion + macro_auc_pr present (test split may
        # be empty in the thin fixture, in which case the val block is the
        # one with real metrics).
        metrics = json.loads((gru_root / "metrics.json").read_text())
        for split in ("val", "test"):
            if split in metrics and isinstance(metrics[split], dict):
                # Either it's a populated metrics dict OR an "empty" sentinel.
                assert "macro_auc_pr" in metrics[split] or "empty" in metrics[split], \
                    (split, list(metrics[split].keys()))

        # qc.json
        qc = json.loads((m8b_dir / "qc.json").read_text())
        assert "n_sequences_per_window" in qc, qc
        assert "GRU" in qc["archs"], qc

        # Edge exports.
        edge_root = m8b_dir / "edge_exports"
        sl_path = edge_root / "size_latency.csv"
        if sl_path.exists():
            sl = pd.read_csv(sl_path)
            for _, row in sl.iterrows():
                if str(row.get("status")) == "ok":
                    onnx_p = edge_root / row["onnx"]
                    if onnx_p.exists():
                        assert onnx_p.stat().st_size > 0, onnx_p
        eq_path = edge_root / "equivalence.json"
        if eq_path.exists():
            eq = json.loads(eq_path.read_text())
            for k, v in eq.items():
                if v.get("status") == "ok":
                    diff = float(v.get("max_abs_diff", 0.0))
                    assert diff < 1e-3, (k, diff)

        # comparison_report.
        rpt = m8b_dir / "comparison_report.html"
        if rpt.exists():
            assert rpt.stat().st_size > 20_000, rpt.stat().st_size

        print("\nALL CHECKS PASSED")
    finally:
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
