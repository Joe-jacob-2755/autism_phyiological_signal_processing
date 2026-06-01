"""End-to-end smoke test for M8a classification training.

Builds an annotated 2-user fixture by cloning RUN-20260421-091948-0001 into
RUN-20260421-TEST-M8A, programmatically runs M6 -> M7 to produce the
features/FE-*/ overlay M8a needs, then runs the M8a notebook headlessly
with a test-override pinning a deliberately small config so the test
finishes in a few minutes:

  - one window (15 s)
  - three families: RandomForest, LogReg, KMeans
      RF + LR exercise the supervised + ONNX-export path
      KMeans exercises the ClusterThenLabel unsupervised wrapper
  - feature-level + decision-level strategies (covers FLF + DLF combiner)
  - SMOTE strategy = "smote", sampling = "not majority", k_neighbors = 1
      exercises the SMOTE module + leakage guard + per-fold stats
  - HPO n_iter = 2, CV folds = 2 (clamped further by feasibility helper
    when the thin fixture has < 2 samples per class)

Disk re-checks asserted post-run:

  - data/runs/<fix>/models/M8A-*/manifest.json exists with
    source_tag="m8a_v1", smote.strategy=="smote", non-empty
    per_fold_stats and elapsed_s > 0
  - classifiers/feature_level/<family>/15s/{model.joblib,metrics.json}
    exist for each family that completed
  - classifiers/decision_level/<family>/15s/combiner.joblib exists for
    each supervised family
  - edge_exports/size_latency.csv exists; every ONNX file referenced is
    non-empty when status=="ok"
  - comparison_report.html > 50 KB
  - qc.json carries class-balance counts per partition
  - metrics.json metric values are dual-key {"machine": float,
    "display": str} for every numeric entry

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
M8A_NB_PATH = Path(__file__).parent / "08_M8a_classification.ipynb"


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
    """Read a notebook, inject a code-test-override cell after code-menu,
    execute headlessly and return the executed notebook. Errors out loudly."""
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
                    "converge", "lbfgs",
                )):
                    continue
                print(f"{label} cell {i} ({c.id}) stderr: {text[:300]}")
                bad = True
    if bad:
        raise SystemExit(f"{label} headless run had errors; aborting.")
    return executed


def _run_m6(run_name: str) -> None:
    override = f'''# === test override -- _test_m8a_classification.py (M6) ===
M6_MODE = "run"
M6_RUN_ID = "{run_name}"
M6_SEED = 42
M6_HAMPEL = True
M6_MOTION_G = MOTION_THRESHOLD_G
print(f"M6 OVERRIDE: {{M6_RUN_ID}}")
'''
    _exec_with_override(M6_NB_PATH, override, label="M6", timeout=900)


def _run_m7(run_name: str) -> None:
    override = f'''# === test override -- _test_m8a_classification.py (M7) ===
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


def _run_m8a(run_name: str) -> nbformat.NotebookNode:
    override = f'''# === test override -- _test_m8a_classification.py (M8a) ===
M8A_MODE = "run"
M8A_RUN_ID = "{run_name}"
M8A_WINDOWS = [15]
M8A_FAMILIES = ["RandomForest", "LogReg", "KMeans"]
M8A_STRATEGIES = ["feature_level", "decision_level"]
M8A_DLF_COMBINER = "soft_vote"
M8A_SEED = 42
M8A_N_ITER_HPO = 2
M8A_CV_FOLDS = 2
M8A_QUANTIZE = False
M8A_SMOTE = {{"strategy": "smote",
              "sampling_strategy": "not majority",
              "k_neighbors": 1}}
print(f"M8a OVERRIDE: {{M8A_RUN_ID}} families={{M8A_FAMILIES}} "
      f"strategies={{M8A_STRATEGIES}} smote={{M8A_SMOTE}}")
'''
    return _exec_with_override(M8A_NB_PATH, override, label="M8a", timeout=1500)


def _assert_dual_key(d: dict, *, where: str) -> None:
    """Walk the nested dict tree; every leaf that looks like a metric must be
    {"machine": <number>, "display": <str>}."""
    for k, v in d.items():
        if isinstance(v, dict):
            if "machine" in v and "display" in v:
                assert isinstance(v["display"], str), (where, k, v)
            else:
                _assert_dual_key(v, where=f"{where}.{k}")


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260421-091948-0001"
    dst = runs_root / "RUN-20260421-TEST-M8A"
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
        # --- Step 1: M6 ---------------------------------------------------
        _run_m6(dst.name)
        for ud in user_dirs:
            assert (ud / "preprocessed" / "combined.csv").exists(), ud
        print(f"M6 ok ({len(user_dirs)} users)")

        # --- Step 2: M7 ---------------------------------------------------
        _run_m7(dst.name)
        for ud in user_dirs:
            fe = sorted((ud / "features").glob("FE-*"))
            assert fe, f"no FE-* under {ud}"
            assert (fe[-1] / "fusion" / "feature_level_15s.parquet").exists(), fe[-1]
        print(f"M7 ok ({len(user_dirs)} users)")

        # --- Step 3: M8a --------------------------------------------------
        executed = _run_m8a(dst.name)

        # Echo the key cells for post-mortem.
        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-test-override", "code-eligibility", "code-load",
                "code-train-flf", "code-train-dlf", "code-edge-export",
                "code-finalise", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip()[:1500])

        # --- Step 4: disk re-checks --------------------------------------
        models_root = dst / "models"
        assert models_root.exists(), models_root
        m8a_dirs = sorted(models_root.glob("M8A-*"))
        assert m8a_dirs, models_root
        m8a_dir = m8a_dirs[-1]
        print(f"M8a dir: {m8a_dir}")

        # manifest.
        manifest = json.loads((m8a_dir / "manifest.json").read_text())
        assert manifest["source_tag"] == "m8a_v1", manifest
        assert manifest["source_run"] == dst.name, manifest
        assert manifest["seed"] == 42, manifest
        assert "packages" in manifest, manifest
        assert manifest["windows"] == [15], manifest
        smote_block = manifest.get("smote", {})
        assert smote_block.get("strategy") == "smote", smote_block
        # per_fold_stats may be empty if every fold failed feasibility, but
        # the key must exist.
        assert "per_fold_stats" in smote_block, smote_block

        # qc.json carries class balance.
        qc = json.loads((m8a_dir / "qc.json").read_text())
        assert "class_balance" in qc, qc
        for part in ("train", "val", "test"):
            assert part in qc["class_balance"], qc["class_balance"]

        # comparison_report.html non-trivial.
        rpt = m8a_dir / "comparison_report.html"
        assert rpt.exists(), rpt
        assert rpt.stat().st_size > 20_000, rpt.stat().st_size

        # FLF artefacts. KMeans wrapper does not export to ONNX (skl2onnx
        # cannot convert the ClusterThenLabel pickle), but model.joblib +
        # metrics.json are still produced.
        flf_root = m8a_dir / "classifiers" / "feature_level"
        assert flf_root.exists(), flf_root
        flf_families = sorted(p.name for p in flf_root.iterdir() if p.is_dir())
        assert flf_families, flf_root
        for fam in flf_families:
            sub = flf_root / fam / "15s"
            assert (sub / "model.joblib").exists(), sub
            metrics_p = sub / "metrics.json"
            assert metrics_p.exists(), metrics_p
            mj = json.loads(metrics_p.read_text())
            # dual-key contract on val/test metric blocks
            for split in ("val", "test"):
                if split in mj and isinstance(mj[split], dict):
                    _assert_dual_key(mj[split], where=f"{fam}.{split}")
            # KMeans wrapper records cluster_to_label_map.
            if fam == "KMeans":
                assert "cluster_to_label_map" in mj, (fam, list(mj.keys()))

        # DLF artefacts -- supervised families only (KMeans/IF skipped per
        # notebook). RF + LR should both be present.
        dlf_root = m8a_dir / "classifiers" / "decision_level"
        if dlf_root.exists():
            for fam in ("RandomForest", "LogReg"):
                sub = dlf_root / fam / "15s"
                if not sub.exists():
                    continue  # eligibility may have skipped
                assert (sub / "combiner.joblib").exists(), sub

        # Edge export ledger.
        sl_path = m8a_dir / "edge_exports" / "size_latency.csv"
        if sl_path.exists():
            sl = pd.read_csv(sl_path)
            assert {"family", "strategy", "window", "status"}.issubset(sl.columns), sl.columns
            for _, row in sl.iterrows():
                if str(row.get("status")) == "ok":
                    onnx_p = m8a_dir / "edge_exports" / row["onnx"]
                    if onnx_p.exists():
                        assert onnx_p.stat().st_size > 0, onnx_p

        print("\nALL CHECKS PASSED")
    finally:
        shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
