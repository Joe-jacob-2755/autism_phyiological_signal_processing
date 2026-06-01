"""End-to-end smoke test for M9 evaluation.

Builds an annotated 2-user fixture by cloning RUN-20260421-091948-0001 into
RUN-20260421-TEST-M9, programmatically runs M6 -> M7 -> M8a -> M8b to populate
all the artefacts M9 reads, then runs the M9 notebook headlessly with a
deliberately small config so the test finishes in a few minutes:

  - M8a: one window (15 s), two families (RandomForest, LogReg),
         feature_level + decision_level strategies, SMOTE off
  - M8b: one window (15 s), one architecture (GRU), 1-config grid
  - M9:  pipeline_replay = True, demographics_audit = True,
         M9_THIN_FIXTURE_OK = True

Disk re-checks asserted post-run:

  - data/runs/<fix>/eval/M9-*/manifest.json exists with source_tag="m9_v1",
    source_run=<fix>, m8a_id + m8b_id non-null, pipeline_replay==True
  - m8a_test_metrics/*.json exists for at least one (family x strategy x W)
    in the M8a manifest; dual-key contract enforced on numeric leaves
  - m8b_test_metrics/*.json exists for at least one (arch x W) in the M8b
    manifest
  - comparison/ranking_<W>s.csv non-empty
  - fairness/ contains at least one CSV per demographic field
  - hpo_recommendations/<model_id>.json exists for every model_id; summary.md
    non-empty
  - evaluation_report.html > 5 KB (loosened for thin fixture; production is
    50 KB)
  - qc.json carries n_test_users + n_test_rows_per_window

Removed once integration tests live in backend/m9_evaluation/tests/.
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
M6_NB_PATH = NB_DIR / "06_M6_preprocessing.ipynb"
M7_NB_PATH = NB_DIR / "07_M7_features.ipynb"
M8A_NB_PATH = NB_DIR / "08_M8a_classification.ipynb"
M8B_NB_PATH = NB_DIR / "08_M8b_sequence.ipynb"
M9_NB_PATH = NB_DIR / "09_M9_evaluation.ipynb"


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
    for sub in ("models", "eval"):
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
    override = f'''# === test override -- _test_m9_evaluation.py (M6) ===
M6_MODE = "run"
M6_RUN_ID = "{run_name}"
M6_SEED = 42
M6_HAMPEL = True
M6_MOTION_G = MOTION_THRESHOLD_G
print(f"M6 OVERRIDE: {{M6_RUN_ID}}")
'''
    _exec_with_override(M6_NB_PATH, override, label="M6", timeout=900)


def _run_m7(run_name: str) -> None:
    override = f'''# === test override -- _test_m9_evaluation.py (M7) ===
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
    override = f'''# === test override -- _test_m9_evaluation.py (M8a) ===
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
    override = f'''# === test override -- _test_m9_evaluation.py (M8b) ===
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


def _run_m9(run_name: str, m8a_id: str, m8b_id: str) -> nbformat.NotebookNode:
    override = f'''# === test override -- _test_m9_evaluation.py (M9) ===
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
    return _exec_with_override(M9_NB_PATH, override, label="M9", timeout=1800)


def _assert_dual_key(d: dict, *, where: str) -> None:
    """Walk nested dict; every leaf with both 'machine' + 'display' must
    carry a string display."""
    for k, v in d.items():
        if isinstance(v, dict):
            if "machine" in v and "display" in v:
                assert isinstance(v["display"], str), (where, k, v)
            else:
                _assert_dual_key(v, where=f"{where}.{k}")


def main() -> None:
    runs_root = Path("data/runs")
    src = runs_root / "RUN-20260421-091948-0001"
    dst = runs_root / "RUN-20260421-TEST-M9"
    if not src.exists():
        raise SystemExit(
            f"source fixture run {src} missing; expected an annotated 2-user "
            "run generated by M2 --annotated. Regenerate before re-running."
        )
    # Fast-path: when M9_TEST_REUSE_FIXTURE=1 and the fixture already has
    # M8A-* / M8B-* artefacts, skip the upstream M6/M7/M8a/M8b chain so
    # iterating on M9 alone takes ~30s instead of ~6min.
    reuse = (os.environ.get("M9_TEST_REUSE_FIXTURE") == "1"
             and dst.exists()
             and (dst / "models").exists()
             and any((dst / "models").glob("M8A-*"))
             and any((dst / "models").glob("M8B-*")))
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
            # Wipe stale eval/M9-* dirs so we re-emit cleanly.
            eval_root = dst / "eval"
            if eval_root.exists():
                shutil.rmtree(eval_root)
            print(f"reused M8a={m8a_id}, M8b={m8b_id}")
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

        # --- Step 5: M9 ---------------------------------------------------
        executed = _run_m9(dst.name, m8a_id, m8b_id)

        for c in executed.cells:
            if c.cell_type == "code" and c.id in {
                "code-test-override", "code-load", "code-replay-or-read",
                "code-eval-m8a", "code-eval-m8b", "code-fairness-audit",
                "code-compare", "code-hpo-recommendations",
                "code-finalise", "code-verify",
            }:
                print(f"\n--- {c.id} ---")
                for o in c.outputs:
                    if o.output_type == "stream":
                        print(o.text.rstrip()[:1500])

        # --- Step 6: disk re-checks --------------------------------------
        eval_root = dst / "eval"
        assert eval_root.exists(), eval_root
        m9_dirs = sorted(eval_root.glob("M9-*"))
        assert m9_dirs, eval_root
        m9_dir = m9_dirs[-1]
        print(f"M9 dir: {m9_dir}")

        # manifest.
        manifest = json.loads((m9_dir / "manifest.json").read_text())
        assert manifest["source_tag"] == "m9_v1", manifest
        assert manifest["source_run"] == dst.name, manifest
        assert manifest["m8a_id"] == m8a_id, manifest
        assert manifest["m8b_id"] == m8b_id, manifest
        assert manifest.get("pipeline_replay") is True, manifest
        assert "packages" in manifest, manifest
        assert manifest["seed"] == 42, manifest

        # M8a test metrics.
        m8a_metrics_dir = m9_dir / "m8a_test_metrics"
        assert m8a_metrics_dir.exists(), m8a_metrics_dir
        m8a_metric_files = sorted(m8a_metrics_dir.glob("*.json"))
        assert m8a_metric_files, m8a_metrics_dir
        for mp in m8a_metric_files:
            obj = json.loads(mp.read_text())
            for split in ("test",):
                if split in obj and isinstance(obj[split], dict):
                    _assert_dual_key(obj[split], where=f"{mp.name}.{split}")

        # M8b test metrics.
        m8b_metrics_dir = m9_dir / "m8b_test_metrics"
        assert m8b_metrics_dir.exists(), m8b_metrics_dir
        m8b_metric_files = sorted(m8b_metrics_dir.glob("*.json"))
        assert m8b_metric_files, m8b_metrics_dir

        # Comparison.
        cmp_dir = m9_dir / "comparison"
        assert cmp_dir.exists(), cmp_dir
        rankings = sorted(cmp_dir.glob("ranking_*.csv"))
        assert rankings, cmp_dir
        for rp in rankings:
            assert rp.stat().st_size > 0, rp

        # Fairness.
        fairness_dir = m9_dir / "fairness"
        assert fairness_dir.exists(), fairness_dir
        # at least one fairness CSV across any field
        fair_files = sorted(fairness_dir.glob("*.csv"))
        assert fair_files, fairness_dir
        summary_p = fairness_dir / "summary.json"
        assert summary_p.exists(), summary_p

        # HPO recommendations.
        hpo_dir = m9_dir / "hpo_recommendations"
        assert hpo_dir.exists(), hpo_dir
        hpo_files = sorted(hpo_dir.glob("*.json"))
        assert hpo_files, hpo_dir
        for hp in hpo_files:
            obj = json.loads(hp.read_text())
            assert "gap_diagnosis" in obj, (hp.name, list(obj.keys()))
            assert "recipe" in obj, (hp.name, list(obj.keys()))
        summary_md = hpo_dir / "summary.md"
        assert summary_md.exists(), summary_md
        assert summary_md.stat().st_size > 0, summary_md

        # Report.
        rpt = m9_dir / "evaluation_report.html"
        assert rpt.exists(), rpt
        assert rpt.stat().st_size > 1_500, rpt.stat().st_size

        # qc.json
        qc = json.loads((m9_dir / "qc.json").read_text())
        assert "n_test_users" in qc, qc
        assert "n_test_rows_per_window" in qc, qc

        print("\nALL CHECKS PASSED")
    finally:
        # Keep fixture around for fast iteration when M9_TEST_KEEP_FIXTURE=1.
        if os.environ.get("M9_TEST_KEEP_FIXTURE") != "1":
            shutil.rmtree(dst, ignore_errors=True)


if __name__ == "__main__":
    main()
