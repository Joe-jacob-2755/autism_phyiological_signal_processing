"""Typer CLI for Module 2 — Signal Generation."""
from __future__ import annotations

import json
from pathlib import Path

import typer
from core.constants import ALL_TARGETS
from core.demographics import DemographicsConfig
from core.output_manager import new_run_id, run_folder

from .config import SimulationConfig
from .exporter import export_packet
from .simulator import SignalSimulator

app = typer.Typer(help="Module 2 — Signal Generation.", no_args_is_help=True)


def _parse_demographics(raw: str | None) -> DemographicsConfig:
    if not raw:
        return DemographicsConfig()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise typer.BadParameter(f"--demographics is not valid JSON: {exc}") from exc
    return DemographicsConfig(**payload)


@app.command()
def generate(
    annotated: bool = typer.Option(True, "--annotated/--no-annotated"),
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
            'Demographics overrides as JSON. Each field accepts "random", a '
            'fixed value, or a {category: count} map summing to n_users. '
            'Example: \'{"autism_severity": {"Severe": 2, "Medium": 2, "Low": 6}}\''
        ),
    ),
) -> None:
    """Generate a synthetic dataset (writes packets to disk)."""
    cfg = SimulationConfig(
        annotated=annotated,
        n_users=n_users,
        duration_s=duration,
        seed=seed,
        noise_profile=noise_profile,  # type: ignore[arg-type]
        events_per_user=(
            "random" if events_per_user.strip().lower() == "random"
            else int(events_per_user)
        ),
        output_dir=output_dir,
        demographics=_parse_demographics(demographics),
    )

    packets = SignalSimulator(cfg).run()
    run_id = new_run_id()
    folder = run_folder(cfg.output_dir, run_id)
    for packet in packets:
        export_packet(packet, folder)

    typer.echo(f"run_id: {run_id}")
    typer.echo(f"output_dir: {folder}")
    typer.echo(f"n_packets: {len(packets)}")


@app.command()
def preview(
    emotion: str = typer.Option(..., help="One of m2 list-emotions"),
    duration: int = typer.Option(30),
    seed: int = typer.Option(42),
    save: Path | None = typer.Option(None, help="Optional CSV output path"),
) -> None:
    """Generate a short single-emotion trace for inspection."""
    raise NotImplementedError("TODO: m2.preview")


@app.command("list-emotions")
def list_emotions() -> None:
    """List supported emotions / target labels."""
    for target in ALL_TARGETS:
        typer.echo(target)


@app.command("list-profiles")
def list_profiles() -> None:
    """Print the available options for each demographic field as JSON."""
    from core.constants import (
        AGE_MAX,
        AGE_MIN,
        DEMOGRAPHIC_COMORBIDITY_WEIGHTS,
        DEMOGRAPHIC_ETHNICITY_WEIGHTS,
        DEMOGRAPHIC_GENDER_WEIGHTS,
        DEMOGRAPHIC_SEVERITY_WEIGHTS,
        DEMOGRAPHIC_VERBAL_WEIGHTS,
    )

    info = {
        "age": {"min": AGE_MIN, "max": AGE_MAX},
        "gender": list(DEMOGRAPHIC_GENDER_WEIGHTS.keys()),
        "ethnicity": list(DEMOGRAPHIC_ETHNICITY_WEIGHTS.keys()),
        "autism_severity": list(DEMOGRAPHIC_SEVERITY_WEIGHTS.keys()),
        "verbal_status": list(DEMOGRAPHIC_VERBAL_WEIGHTS.keys()),
        "comorbidity": list(DEMOGRAPHIC_COMORBIDITY_WEIGHTS.keys()),
    }
    typer.echo(json.dumps(info, indent=2))


@app.command("describe-config")
def describe_config() -> None:
    """Print the resolved SimulationConfig as JSON."""
    typer.echo(SimulationConfig().model_dump_json(indent=2))
