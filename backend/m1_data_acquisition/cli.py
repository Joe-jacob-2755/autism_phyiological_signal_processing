"""Typer CLI for Module 1 — Data Acquisition."""
from __future__ import annotations

import json
from pathlib import Path

import typer
from core.demographics import DemographicsConfig

from .modes import create_from_source, import_dataset

app = typer.Typer(
    help="Module 1 — Data Acquisition (ingress only).",
    no_args_is_help=True,
)


def _parse_demographics(raw: str | None) -> DemographicsConfig:
    if not raw:
        return DemographicsConfig()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"--demographics is not valid JSON: {exc}") from exc
    return DemographicsConfig(**payload)


@app.command()
def create(
    source: str = typer.Option("simulated", help="simulated | device"),
    annotated: bool = typer.Option(False, "--annotated/--no-annotated"),
    n_users: int = typer.Option(2),
    duration: int = typer.Option(240),
    seed: int = typer.Option(42),
    noise_profile: str = typer.Option("typical", help="clean | typical | noisy"),
    events_per_user: str = typer.Option(
        "6", help="Integer count or 'random'"
    ),
    output_dir: Path = typer.Option(Path("data/runs")),
    demographics: str | None = typer.Option(
        None,
        help=(
            "Demographics overrides as JSON (same schema as "
            "`pipeline m2 generate --demographics`)."
        ),
    ),
) -> None:
    """Create a new dataset (delegates to M2 when source=simulated)."""
    events_spec: int | str = (
        "random" if events_per_user.strip().lower() == "random"
        else int(events_per_user)
    )

    run_id, folder, packets = create_from_source.run(
        source=source,
        annotated=annotated,
        n_users=n_users,
        duration_s=duration,
        seed=seed,
        output_dir=output_dir,
        events_per_user=events_spec,
        noise_profile=noise_profile,
        demographics=_parse_demographics(demographics),
    )

    typer.echo(f"run_id: {run_id}")
    typer.echo(f"output_dir: {folder}")
    typer.echo(f"n_packets: {len(packets)}")


@app.command("import-run")
def import_run(
    run_id: str = typer.Argument(...),
    root: Path = typer.Option(Path("data/runs"), help="Runs root directory"),
) -> None:
    """Import packets from a previous run id."""
    packets = import_dataset.from_run(run_id, root=root)
    typer.echo(f"run_id: {run_id}")
    typer.echo(f"n_packets: {len(packets)}")
    for packet in packets:
        labels = (
            sorted(packet.combined["target_label"].unique().tolist())
            if packet.is_annotated
            else []
        )
        typer.echo(
            f"  {packet.user_id}: signals={list(packet.signals)} "
            f"annotated={packet.is_annotated} labels={labels}"
        )


@app.command("import-path")
def import_path(path: Path = typer.Argument(...)) -> None:
    """Import packets from a filesystem path."""
    packets = import_dataset.from_path(path)
    typer.echo(f"path: {path}")
    typer.echo(f"n_packets: {len(packets)}")


@app.command()
def live(
    source: str = typer.Option("device", help="device | replay"),
    duration: int = typer.Option(300),
    annotated: bool = typer.Option(False, "--annotated/--no-annotated"),
    run_id: str | None = typer.Option(None, help="Required when source=replay"),
) -> None:
    """Start a live ingestion session."""
    raise NotImplementedError("TODO: m1.live")


@app.command("list-runs")
def list_runs(
    root: Path = typer.Option(Path("data/runs"), help="Runs root directory"),
) -> None:
    """List previously created runs."""
    runs = import_dataset.list_runs(root=root)
    if not runs:
        typer.echo("(no runs)")
        return
    for run_id in runs:
        typer.echo(run_id)


@app.command()
def health() -> None:
    """M1 health check."""
    typer.echo("m1: ok")
