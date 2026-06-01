"""Top-level Typer dispatcher for the V3 pipeline.

Subcommands available today:
    pipeline deploy ...    apply best model to fresh user data

Subcommands coming in Phase B (per-module + pipeline run):
    pipeline m1 ...        list / inspect runs
    pipeline m2 generate   synthesise users
    pipeline m4 split      train/val/test split
    pipeline m6 preprocess clean signals
    pipeline m7 features   extract features
    pipeline m8a train     classification zoo
    pipeline m8b train     sequence models
    pipeline m9 evaluate   test-set scoring
    pipeline m9b confidence calibration
    pipeline m10 xai       SHAP / IG
    pipeline run --from m1 --to m10  end-to-end driver
"""
from __future__ import annotations

import typer

from backend.deploy.cli import app as deploy_app
from backend.pipeline.cli import app as pipeline_app
from backend.pipeline.modules import (
    m1_app, m2_app, m3_app, m4_app, m5_app, m6_app, m7_app,
    m8a_app, m8b_app, m9_app, m9b_app, m10_app,
)


app = typer.Typer(help="V3 pipeline: per-module CLIs + end-to-end runner + deploy.",
                  no_args_is_help=True)

# End-to-end driver and deploy.
app.add_typer(pipeline_app, name="run",
              help="Run M1 -> M10 end-to-end (fresh RUN-* each call).")
app.add_typer(deploy_app, name="deploy",
              help="Run the selected best model on fresh unannotated user data.")

# Per-module step-by-step subcommands (each runs the matching notebook).
app.add_typer(m1_app, name="m1")
app.add_typer(m2_app, name="m2")
app.add_typer(m3_app, name="m3")
app.add_typer(m4_app, name="m4")
app.add_typer(m5_app, name="m5")
app.add_typer(m6_app, name="m6")
app.add_typer(m7_app, name="m7")
app.add_typer(m8a_app, name="m8a")
app.add_typer(m8b_app, name="m8b")
app.add_typer(m9_app, name="m9")
app.add_typer(m9b_app, name="m9b")
app.add_typer(m10_app, name="m10")


if __name__ == "__main__":
    app()
