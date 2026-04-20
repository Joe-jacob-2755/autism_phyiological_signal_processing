"""Root Typer app — mounts per-module CLIs."""
from __future__ import annotations

import typer
from m1_data_acquisition.cli import app as m1_app
from m2_signal_generation.cli import app as m2_app

app = typer.Typer(
    name="pipeline",
    help="Autistic Children: Behavioural Analysis and Prediction pipeline.",
    no_args_is_help=True,
)
app.add_typer(m1_app, name="m1", help="Module 1 — Data Acquisition.")
app.add_typer(m2_app, name="m2", help="Module 2 — Signal Generation.")


if __name__ == "__main__":
    app()
