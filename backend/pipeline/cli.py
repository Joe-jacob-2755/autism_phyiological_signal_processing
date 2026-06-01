"""Typer CLI for the pipeline runner: `pipeline run [--thin]`."""
from __future__ import annotations

import sys

import typer

from backend.pipeline.runner import run_pipeline


app = typer.Typer(help="Run the M1 -> M10 pipeline end-to-end (fresh RUN-* each call).",
                  no_args_is_help=True)


@app.command()
def all(
    thin: bool = typer.Option(False, "--thin",
                               help="Plumbing-check scope (5 users x 240 s, ~10 min)."),
):
    """Run the full pipeline. Default = researcher scale (15 users x 1800 s)."""
    rc = run_pipeline(thin=thin)
    sys.exit(rc)


if __name__ == "__main__":
    app()
