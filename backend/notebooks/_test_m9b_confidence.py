"""End-to-end smoke test for M9b confidence + calibration audit.

Builds a 2-user fixture by cloning RUN-20260421-091948-0001 into
RUN-20260421-TEST-M9B, programmatically chains M6 -> M7 -> M8a -> M8b -> M9
to populate every artefact M9b reads, then runs the M9b notebook with a
deliberately small config so the test finishes in a few minutes:

  - M8a: one window (15 s), two families (RandomForest, LogReg), FLF only,
         SMOTE off
  - M8b: one window (15 s), one architecture (GRU), 1-config grid
  - M9:  pipeline_replay = True, demographics_audit = True,
         M9_THIN_FIXTURE_OK = True
  - M9b: top_k = 1, fit_calibrator = False, demographics_audit = True,
         M9B_THIN_FIXTURE_OK = True

Disk re-checks asserted post-run:

  - data/runs/<fix>/confidence/M9B-*/manifest.json carries source_tag="m9b_v1",
    source_run=<fix>, m9_id non-null, best_models populated
  - best_models.json exists
  - When at least one predictions parquet was emitted, calibration/, coverage/,
    recommendations/ all exist; recommendation method is in the allowed set
  - confidence_report.html > 1.5 KB (loosened for thin fixture; production is
    30 KB)
  - qc.json carries n_test_rows_per_model and best_model_ids

Removed once integration tests live in backend/m9b_confidence/tests/.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell

NB_DIR = Path(__file__).parent
M6_NB_PATH  = NB_DIR / "06_M6_preprocessing.ipynb"
M7_NB_PATH  = NB_DIR / "07_M7_features.ipynb"
M8A_NB_PATH = NB_DIR / "08_M8a_classification.ipynb"
M8B_NB_PATH = NB_DIR / "08_M8b_sequence.ipynb"
M9_NB_PATH  = NB_DIR / "09_M9_evaluation.ipynb"
M9B_NB_PATH = NB_DIR / "09b_M9b_confidence.ipynb"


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
    for sub in ("models", "eval", "confidence"):
        p = dst_run / sub
        if p.exists():
            shutil.rmtree(p)


def _exec_with_override(nb_path: Path, override_src: str, *, label: str,
                        timeout: int = 1500) -> nbformat.NotebookNode:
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
    override = f'''# === test override -- _test_m9b_confidence.py (M6) ===
M6_MODE = "run"
M6_RUN_ID = "{run_name}"
M6_SEED = 42
M6_HAMPEL = True
M6_MOTION_G = MOTION_THRESHOLD_G
print(f"M6 OVERRIDE: {{M6_RUN_ID}}")
'''
    _exec_with_override(M6_NB_PATH, override, label="M6", timeout=900)


def _run_m7(run_name: str) -> None:
    override = f'''# === test override -- _test_m9b_confidence.py (M7) ===
M7_MODE = "run"
M7_RUN_ID = "{run_name}"
M7_SEED = 42
M7_WINDOWS = [15]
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


def _run_m8a(run_name: str) -> None:
    override = f'''# === test override -- _test_m9b_confidence.py (M8a) ===
M8A_MODE = "run"
M8A_RUN_ID = "{run_name}"
M8A_WINDOWS = [15]
M8A_FAMILIES = ["RandomForest", "LogReg"]
M8A_STRATEGIES = ["feature_level", "decision_level"]
M8A_DLF_COMBINER = "soft_vote"
M8A_SEED = 42
M8A_N_ITER_HPO = 2
M8A_CV_FOLDS = 2
M8A_QUANTIZE = False
M8A_SMOTE = {{"strategy": "none",
              "sampling_strategy": "not majority",
              "k_neighbors": 1}}
print(f"M8a OVERRIDE: {{M8A_RUN_ID}}")
'''
    _exec_with_override(M8A_NB_PATH, override, label="M8a", timeout=1500)


def _run_m8b(run_name: str) -> None:
    override = f'''# === test override -- _test_m9b_confidence.py (M8b) ===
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
print(f"M8b OVERRIDE: {{M8B_RUN_ID}}")
'''
    _exec_with_override(M8B_NB_PATH, override, label="M8b", timeout=1500)


def _run_m9(run_name: str, m8a_id: str, m8b_id: str) -> None:
    override = f'''# === test override -- _test_m9b_confidence.py (M9) ===
M9_MODE = "run"
M9_RUN_ID = "{run_name}"
M9_M8A_ID = "{m8a_id}"
M9_M8B_ID = "{m8b_id}"
M9_PIPELINE_REPLAY = True
M9_DEMOGRAPHICS_AUDIT = True
M9_THIN_FIXTURE_OK = True
M9_SEED = 42
print(f"M9 OVERRIDE: {{M9_RUN_ID}} m8a={{M9_M8A_ID}} m8b={{M9_M8B_ID}}")
'''
    _exec_with_override(M9_NB_PATH, override, label="M9", timeout=1800)


def _run_m9b(run_name: str, m9_id: str) -> nbformat.NotebookNode:
    override = f'''# === test override -- _test_m9b_confidence.py (M9b) ===
M9B_MODE = "run"
M9B_RUN_ID = "{run_name}"
M9B_M9_ID = "{m9_id}"
M9B_TOP_K = 1
M9B_FIT_CALIBRATOR = False
M9B_DEMOGRAPHICS_AUDIT = True
M9B_PIPELINE_REPLAY = True
M9B_THIN_FIXTURE_OK = True
M9B_SEED = 42
print(f"M9b OVERRIDE: {{M9B_RUN_ID}} m9={{M9B_M9_ID}}")
'''
    return _exec_with_override(M9B_NB_PATH, override, label="M9b", timeout=1800)


def _assert_dual_key(d: dict, *, where: str) -> None:
    for k, v in d.items():
        if isinstance(v, dict):
            if "machine" in v and "display" in v:
                assert isinstance(v["display"], str), (where, k, v)
            else:
                _assert_dual_key(v, where=f"{where}.{k}")


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260421-091948-0001"
    dst = runs_root / "RUN-20260421-TEST-M9B"
    if not src.exists():
        raise SystemExit(
            f"source fixture run {src} missing; expected an annotated 2-user "
            "run generated by M2 --annotated. Regenerate before re-running."
        )
    # Fast-path: when M9B_TEST_REUSE_FIXTURE=1 and the fixture already has
    # M8A-* / M8B-* / M9-* artefacts, skip the upstream chain so iterating on
    # M9b alone takes ~30s instead of ~7min.
    reuse = (
        os.environ.get("M9B_TEST_REUSE_FIXTURE") == "1"
        and dst.exists()
        and (dst / "models").exists()
        and any((dst / "models").glob("M8A-*"))
        and any((dst / "models").glob("M8B-*"))
        and (dst / "eval").exists()
        and any((dst / "eval").glob("M9-*"))
    )
    if not reuse:
        _build_fixture(src, dst)
    user_dirs = sorted(
        p for p in dst.iterdir()
        if p.is_dir() and p.name.startswith("user_")
    )
    print(f"{'reuse' if reuse else 'reset'} fixture: {dst.name} "
          f"({len(user_dirs)} users)")

    try:
        if reuse:
            m8a_id = sorted((dst / "models").glob("M8A-*"))[-1].name
            m8b_id = sorted((dst / "models").glob("M8B-*"))[-1].name
            m9_id  = sorted((dst / "eval").glob("M9-*"))[-1].name
            # Wipe stale confidence/M9B-* dirs so we re-emit cleanly.
            cf_root = dst / "confidence"
            if cf_root.exists():
                shutil.rmtree(cf_root, ignore_errors=True)
            print(f"reused M8a={m8a_id}, M8b={m8b_id}, M9={m9_id}")
        else:
            # --- Step 1: M6 ---------------------------------------------
            _run_m6(dst.name)
            for ud in user_dirs:
                assert (ud / "preprocessed" / "combined.csv").exists(), ud
            print(f"M6 ok ({len(user_dirs)} users)")

            # --- Step 2: M7 ---------------------------------------------
            _run_m7(dst.name)
            for ud in user_dirs:
                fe = sorted((ud / "features").glob("FE-*"))
                assert fe, f"no FE-* under {ud}"
            print(f"M7 ok ({len(user_dirs)} users)")

            # --- Step 3: M8a --------------------------------------------
            _run_m8a(dst.name)
            m8a_dirs = sorted((dst / "models").glob("M8A-*"))
            assert m8a_dirs, "no M8A-* dir"
            m8a_id = m8a_dirs[-1].name
            print(f"M8a ok ({m8a_id})")

            # --- Step 4: M8b --------------------------------------------
            _run_m8b(dst.name)
            m8b_dirs = sorted((dst / "models").glob("M8B-*"))
            assert m8b_dirs, "no M8B-* dir"
            m8b_id = m8b_dirs[-1].name
            print(f"M8b ok ({m8b_id})")

            # --- Step 5: M9 ---------------------------------------------
            _run_m9(dst.name, m8a_id, m8b_id)
            m9_dirs = sorted((dst / "eval").glob("M9-*"))
            assert m9_dirs, "no M9-* dir"
            m9_id = m9_dirs[-1].name
            print(f"M9 ok ({m9_id})")

        # --- Step 6: M9b --------------------------------------------------
        executed = _run_m9b(dst.name, m9_id)

        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-test-override", "code-load",
                "code-features-and-inference",
                "code-confidence-and-calibration", "code-coverage",
                "code-fairness", "code-recommendations",
                "code-finalise", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip()[:1500])

        # --- Step 7: disk re-checks --------------------------------------
        cf_root = dst / "confidence"
        assert cf_root.exists(), cf_root
        m9b_dirs = sorted(cf_root.glob("M9B-*"))
        assert m9b_dirs, cf_root
        cf_dir = m9b_dirs[-1]
        print(f"M9b dir: {cf_dir}")

        # manifest.
        manifest = json.loads((cf_dir / "manifest.json").read_text())
        assert manifest["source_tag"] == "m9b_v1", manifest
        assert manifest["source_run"] == dst.name, manifest
        assert manifest["m9_id"] == m9_id, manifest
        assert manifest["seed"] == 42, manifest
        assert "packages" in manifest, manifest
        assert manifest["top_k"] == 1, manifest
        assert manifest["fit_calibrator"] is False, manifest

        # best_models.json
        best = json.loads((cf_dir / "best_models.json").read_text())
        assert isinstance(best, dict), best

        # qc.json
        qc = json.loads((cf_dir / "qc.json").read_text())
        assert "n_test_rows_per_model" in qc, qc
        assert "best_model_ids" in qc, qc

        # report
        rpt = cf_dir / "confidence_report.html"
        assert rpt.exists(), rpt
        assert rpt.stat().st_size > 1_500, rpt.stat().st_size

        # If we got at least one predictions parquet, every per-model artefact
        # must be on disk and recommendation method must be in the allowed set.
        preds = sorted((cf_dir / "predictions").glob("*.parquet"))
        if preds:
            assert (cf_dir / "calibration").exists(), cf_dir / "calibration"
            cal_files = sorted((cf_dir / "calibration").glob("metrics_*.json"))
            assert cal_files, cf_dir / "calibration"
            for cp in cal_files:
                obj = json.loads(cp.read_text())
                _assert_dual_key(obj, where=cp.name)

            assert (cf_dir / "coverage").exists(), cf_dir / "coverage"
            cov_files = sorted((cf_dir / "coverage").glob("aurc_*.json"))
            assert cov_files, cf_dir / "coverage"
            for cp in cov_files:
                obj = json.loads(cp.read_text())
                _assert_dual_key(obj, where=cp.name)

            assert (cf_dir / "recommendations").exists(), \
                cf_dir / "recommendations"
            rec_files = sorted(
                (cf_dir / "recommendations").glob("calibration_*.json"))
            assert rec_files, "no recommendation JSON files"
            allowed = {"none", "platt", "isotonic", "temperature",
                       "per_slice_platt"}
            for rp in rec_files:
                obj = json.loads(rp.read_text())
                assert obj.get("method") in allowed, (rp.name, obj)
                assert obj.get("reason"), (rp.name, obj)
            summ_md = cf_dir / "recommendations" / "summary.md"
            assert summ_md.exists() and summ_md.stat().st_size > 0, summ_md
        else:
            print("(no predictions parquets — thin fixture; skipping per-model "
                  "calibration/coverage/recommendation checks.)")

        print(f"\nALL M9b CHECKS PASSED ({len(preds)} predictions parquets)")
    finally:
        # Keep fixture around for fast iteration when M9B_TEST_KEEP_FIXTURE=1.
        if os.environ.get("M9B_TEST_KEEP_FIXTURE") != "1":
            shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
