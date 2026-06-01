"""Per-module CLIs (`pipeline m1`, `pipeline m2`, ..., `pipeline m10`).

Every subcommand calls `backend.pipeline.direct.run_module_in_process(...)`
which exec's the matching builder cells in a shared namespace — same
semantics as nbclient but in-process (no kernel startup).

M1 and M2 don't have builders yet, so they fall back to nbclient via the
existing notebook files. Everything else is direct.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import typer

from backend.pipeline.direct import run_module_in_process


_NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"


# ─── nbclient fallback (M1/M2 only — they have no builder) ────────────


def _exec_notebook(nb_name: str, override_src: str | None = None,
                   *, timeout: int = 3600,
                   after_cell_id: str = "code-menu") -> int:
    """Run a notebook headlessly via nbclient. Returns 0 / 1."""
    import nbformat
    from nbclient import NotebookClient
    from nbformat.v4 import new_code_cell

    nb_path = _NB_DIR / nb_name
    if not nb_path.exists():
        typer.echo(f"Notebook not found: {nb_path}", err=True)
        return 1
    nb = nbformat.read(nb_path, as_version=4)

    if override_src:
        try:
            after_idx = next(
                i for i, c in enumerate(nb.cells)
                if c.cell_type == "code" and c.id == after_cell_id
            ) + 1
            nb.cells.insert(after_idx, new_code_cell(override_src,
                                                     id="code-test-override"))
        except StopIteration:
            typer.echo(f"  no '{after_cell_id}' cell — running with defaults",
                        err=True)

    client = NotebookClient(
        copy.deepcopy(nb), timeout=timeout, kernel_name="python3",
        allow_errors=True,
        resources={"metadata": {"path": str(_NB_DIR.parent)}},
    )
    try:
        executed = client.execute()
    except Exception as ex:
        typer.echo(f"  nbclient raised: {ex!r}", err=True)
        return 1

    bad = False
    for i, c in enumerate(executed.cells):
        if c.cell_type != "code":
            continue
        for o in (c.outputs or []):
            if o.output_type == "error":
                typer.echo(f"  cell {i} ({c.id}): {o.get('ename')}: {o.get('evalue')}",
                            err=True)
                bad = True
    return 0 if not bad else 1


# ─── M1: viewer (nbclient — no builder) ──────────────────────────────


def _make_m1_app() -> typer.Typer:
    a = typer.Typer(help="M1 — data acquisition viewer (read-only).",
                    no_args_is_help=True)

    @a.command()
    def inspect():
        """Open the M1 viewer notebook and list available runs."""
        sys.exit(_exec_notebook("01_M1_basics.ipynb", timeout=300))

    return a


# ─── M2: synthetic generation (nbclient — no builder) ────────────────


def _make_m2_app() -> typer.Typer:
    a = typer.Typer(help="M2 — synthetic signal generation.", no_args_is_help=True)

    @a.command()
    def generate(
        n_users: int = typer.Option(15, "--n-users", "-n"),
        duration_s: int = typer.Option(1800, "--duration", "-d"),
        events_per_user: int = typer.Option(12, "--events-per-user"),
        event_duration_s: int = typer.Option(30, "--event-duration"),
        seed: int = typer.Option(42, "--seed", "-s"),
        annotated: bool = typer.Option(True, "--annotated/--no-annotated"),
    ):
        """Synthesise a fresh RUN-* with the requested cohort size."""
        ov = (f'M2_MODE = {"annotated" if annotated else "run"!r}\n'
              f'M2_IS_ANNOTATED = {bool(annotated)}\n'
              f'M2_N_USERS = {int(n_users)}\n'
              f'M2_DURATION_S = {int(duration_s)}\n'
              f'M2_EVENTS_PER_USER = {int(events_per_user)}\n'
              f'M2_EVENT_DURATION_S = {int(event_duration_s)}\n'
              f'M2_SEED = {int(seed)}\n'
              f'print(f"M2 OVERRIDE: {{M2_N_USERS}}u x {{M2_DURATION_S}}s "\n'
              f'      f"annotated={{M2_IS_ANNOTATED}}")\n')
        sys.exit(_exec_notebook("02_M2_signal_generation.ipynb", ov, timeout=3600))

    return a


# ─── direct-call factory for M3..M10 ─────────────────────────────────


def _make_direct_subapp(
    module_name: str,
    command_name: str,
    help_text: str,
    *,
    extra_options: list[tuple[str, str, Any, str]] | None = None,
) -> typer.Typer:
    """Build a Typer subapp that calls run_module_in_process directly.

    extra_options: list of (kwarg_name, cli_flag, default, help) for
    module-specific flags (e.g. m9 needs --m8a-id).
    """
    a = typer.Typer(help=help_text, no_args_is_help=True)
    extra_options = extra_options or []

    # We can't use a dynamically-built signature with Typer, so write the
    # body explicitly per module via a closure.
    def _runner(**kwargs):
        ns = run_module_in_process(module_name, mode="run", **kwargs)
        report_key = f"_{module_name}_save_report"
        report = ns.get(report_key, {}) or {}
        rid = report.get(f"{module_name}_id") or report.get("out_dir") or "(no manifest)"
        typer.echo(f"{module_name.upper()} ok: {rid}")

    return a, _runner


def _make_m3_app() -> typer.Typer:
    a = typer.Typer(help="M3 — annotation overlay.", no_args_is_help=True)

    @a.command()
    def run(run_id: str = typer.Option(..., "--run-id")):
        ns = run_module_in_process("m3", run_id=run_id, mode="continue")
        typer.echo(f"M3 ok: {ns.get('_m3_save_report', {})}")

    return a


def _make_m4_app() -> typer.Typer:
    a = typer.Typer(help="M4 — train/val/test split.", no_args_is_help=True)

    @a.command()
    def run(
        run_id: str = typer.Option(..., "--run-id"),
        seed: int = typer.Option(42, "--seed"),
        strategy: str = typer.Option("random", "--strategy"),
    ):
        ns = run_module_in_process(
            "m4", run_id=run_id, mode="run",
            seed=seed, strategy=strategy,
        )
        report = ns.get("_m4_save_report", {}) or {}
        typer.echo(f"M4 ok: {report.get('split_id')}")

    return a


def _make_m5_app() -> typer.Typer:
    a = typer.Typer(help="M5 — exploratory data analysis report.",
                    no_args_is_help=True)

    @a.command()
    def run(
        run_id: str = typer.Option(..., "--run-id"),
        seed: int = typer.Option(42, "--seed"),
        enable_tsne: bool = typer.Option(True, "--tsne/--no-tsne"),
    ):
        ns = run_module_in_process(
            "m5", run_id=run_id, mode="run",
            seed=seed, enable_tsne=enable_tsne,
        )
        # M5 doesn't have run_m5/_m5_save_report; show the EDA-* dir if present.
        eda_id = ns.get("_eda_id", "(unknown)")
        typer.echo(f"M5 ok: {eda_id}")

    return a


def _make_m6_app() -> typer.Typer:
    a = typer.Typer(help="M6 — signal preprocessing.", no_args_is_help=True)

    @a.command()
    def run(run_id: str = typer.Option(..., "--run-id")):
        ns = run_module_in_process("m6", run_id=run_id, mode="run")
        report = ns.get("_m6_save_report", {}) or {}
        typer.echo(f"M6 ok: {report.get('pp_id') or report.get('out_dir')}")

    return a


def _make_m7_app() -> typer.Typer:
    a = typer.Typer(help="M7 — feature engineering + selection.",
                    no_args_is_help=True)

    @a.command()
    def run(
        run_id: str = typer.Option(..., "--run-id"),
        windows: str = typer.Option("15,30", "--windows",
                                     help="Comma-separated window sizes (s)."),
    ):
        win_list = [int(x.strip()) for x in windows.split(",") if x.strip()]
        ns = run_module_in_process(
            "m7", run_id=run_id, mode="run", windows=win_list,
        )
        report = ns.get("_m7_save_report", {}) or {}
        typer.echo(f"M7 ok: {report.get('fe_id') or '(no manifest)'}")

    return a


def _make_m8a_app() -> typer.Typer:
    a = typer.Typer(help="M8a — classification (sklearn + XGBoost).",
                    no_args_is_help=True)

    @a.command()
    def run(
        run_id: str = typer.Option(..., "--run-id"),
        families: str = typer.Option(
            "RandomForest,LogReg,SVM,DecisionTree",
            "--families", help="Comma-separated family list."),
        n_iter_hpo: int = typer.Option(10, "--n-iter-hpo"),
    ):
        fam_list = [x.strip() for x in families.split(",") if x.strip()]
        ns = run_module_in_process(
            "m8a", run_id=run_id, mode="run",
            families=fam_list, n_iter_hpo=n_iter_hpo,
        )
        report = ns.get("_m8a_save_report", {}) or {}
        typer.echo(f"M8a ok: {report.get('m8a_id')}")

    return a


def _make_m8b_app() -> typer.Typer:
    a = typer.Typer(help="M8b — sequence (BiLSTM + GRU).", no_args_is_help=True)

    @a.command()
    def run(
        run_id: str = typer.Option(..., "--run-id"),
        archs: str = typer.Option("BiLSTM,GRU", "--archs"),
        epochs: int = typer.Option(10, "--epochs"),
    ):
        arch_list = [x.strip() for x in archs.split(",") if x.strip()]
        ns = run_module_in_process(
            "m8b", run_id=run_id, mode="run",
            archs=arch_list, epochs=epochs,
        )
        report = ns.get("_m8b_save_report", {}) or {}
        typer.echo(f"M8b ok: {report.get('m8b_id')}")

    return a


def _make_m9_app() -> typer.Typer:
    a = typer.Typer(help="M9 — evaluation + HPO recommendations.",
                    no_args_is_help=True)

    @a.command()
    def evaluate(
        run_id: str = typer.Option(..., "--run-id"),
        m8a_id: str = typer.Option(..., "--m8a-id"),
        m8b_id: str | None = typer.Option(None, "--m8b-id"),
    ):
        ns = run_module_in_process(
            "m9", run_id=run_id, mode="run",
            m8a_id=m8a_id, m8b_id=m8b_id,
            pipeline_replay=True, demographics_audit=True,
            thin_fixture_ok=False, seed=42,
        )
        report = ns.get("_m9_save_report", {}) or {}
        typer.echo(f"M9 ok: {report.get('m9_id') or report.get('out_dir')}")

    return a


def _make_m9b_app() -> typer.Typer:
    a = typer.Typer(help="M9b — confidence + calibration.", no_args_is_help=True)

    @a.command()
    def confidence(
        run_id: str = typer.Option(..., "--run-id"),
        m9_id: str = typer.Option(..., "--m9-id"),
        top_k: int = typer.Option(3, "--top-k"),
        fit_calibrator: bool = typer.Option(True,
                                              "--fit-calibrator/--no-fit-calibrator"),
    ):
        ns = run_module_in_process(
            "m9b", run_id=run_id, mode="run",
            m9_id=m9_id, top_k=top_k, fit_calibrator=fit_calibrator,
            demographics_audit=True, pipeline_replay=True,
            thin_fixture_ok=False, seed=42,
        )
        report = ns.get("_m9b_save_report", {}) or {}
        typer.echo(f"M9b ok: {report.get('m9b_id') or report.get('out_dir')}")

    return a


def _make_m10_app() -> typer.Typer:
    a = typer.Typer(help="M10 — post-hoc XAI (SHAP + IG).", no_args_is_help=True)

    @a.command()
    def xai(
        run_id: str = typer.Option(..., "--run-id"),
        m9b_id: str = typer.Option(..., "--m9b-id"),
        top_k: int = typer.Option(1, "--top-k"),
    ):
        ns = run_module_in_process(
            "m10", run_id=run_id, mode="run",
            m9b_id=m9b_id, top_k=top_k,
            demographics_audit=True, pipeline_replay=False,
            thin_fixture_ok=False, seed=42,
        )
        report = ns.get("_m10_save_report", {}) or {}
        typer.echo(f"M10 ok: {report.get('m10_id') or report.get('out_dir')}")

    return a


# Public Typer apps registered by backend.cli.
m1_app = _make_m1_app()
m2_app = _make_m2_app()
m3_app = _make_m3_app()
m4_app = _make_m4_app()
m5_app = _make_m5_app()
m6_app = _make_m6_app()
m7_app = _make_m7_app()
m8a_app = _make_m8a_app()
m8b_app = _make_m8b_app()
m9_app = _make_m9_app()
m9b_app = _make_m9b_app()
m10_app = _make_m10_app()
