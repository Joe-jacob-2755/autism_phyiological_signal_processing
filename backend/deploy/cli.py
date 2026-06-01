"""Typer CLI for the deploy runner: `pipeline deploy --input <dir> --output <dir>`."""
from __future__ import annotations

from pathlib import Path

import typer

from backend.deploy.runner import deploy_predict


app = typer.Typer(help="Apply the selected M9b best model to a folder of fresh users.",
                  no_args_is_help=True)


@app.command()
def predict(
    input: Path = typer.Option(..., "--input", "-i",
                                help="Folder containing user_* subfolders with raw CSVs."),
    output: Path = typer.Option(..., "--output", "-o",
                                 help="Where to write per-user predictions.csv + manifest.json."),
    m9b_id: str | None = typer.Option(None, "--m9b-id",
                                       help="Pin a specific M9B-* (else: latest)."),
    m8a_id: str | None = typer.Option(None, "--m8a-id",
                                       help="Pin a specific M8A-* (else: latest)."),
    m8b_id: str | None = typer.Option(None, "--m8b-id",
                                       help="Pin a specific M8B-* (only if --use-sequence)."),
    train_run_id: str | None = typer.Option(None, "--train-run-id",
                                             help="Pin a specific RUN-* (else: latest)."),
    window_s: int = typer.Option(15, "--window-s", "-w",
                                  help="Sliding window size (s). Must match a trained model."),
    stride_s: float = typer.Option(5.0, "--stride-s", "-s",
                                    help="Sliding window stride (s)."),
    no_calibrator: bool = typer.Option(False, "--no-calibrator",
                                        help="Skip the M9b fitted calibrator."),
    use_sequence: bool = typer.Option(False, "--use-sequence",
                                       help="Also load + run the M8b sequence model."),
):
    """Predict on each user_* folder under --input. See `backend.deploy` for layout."""
    deploy_predict(
        input_dir=input,
        output_dir=output,
        m9b_id=m9b_id,
        m8a_id=m8a_id,
        m8b_id=m8b_id,
        train_run_id=train_run_id,
        window_s=window_s,
        stride_s=stride_s,
        use_calibrator=not no_calibrator,
        use_sequence=use_sequence,
    )


if __name__ == "__main__":
    app()
