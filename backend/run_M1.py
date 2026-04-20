"""Interactive launcher for Module 1 (Data Acquisition).

Walks the user through:
    1. Pick an M1 mode (create new / import existing).
    2. For `create`: prompt for M1 options, then per-field demographics
       (random / fixed / mix) that get forwarded to M2.
    3. After acquisition, offer to continue to annotation (M3 -- stub).

Run it from the backend/ directory:

    python run_M1.py
"""
from __future__ import annotations

from pathlib import Path

from core.constants import (
    AGE_MAX,
    AGE_MIN,
    DEMOGRAPHIC_COMORBIDITY_WEIGHTS,
    DEMOGRAPHIC_ETHNICITY_WEIGHTS,
    DEMOGRAPHIC_GENDER_WEIGHTS,
    DEMOGRAPHIC_SEVERITY_WEIGHTS,
    DEMOGRAPHIC_VERBAL_WEIGHTS,
)
from core.demographics import DemographicsConfig, FieldSpec
from core.pipeline_packet import PipelinePacket
from core.quick_viz import plot_run
from m1_data_acquisition.modes import create_from_source, import_dataset
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

console = Console()

# Resolve runs root relative to the script so the launcher works
# regardless of where the user invokes it from.
_BACKEND_DIR = Path(__file__).resolve().parent
DEFAULT_RUNS_ROOT = _BACKEND_DIR / "data" / "runs"

FIELD_CHOICES: dict[str, list[str]] = {
    "gender": list(DEMOGRAPHIC_GENDER_WEIGHTS),
    "ethnicity": list(DEMOGRAPHIC_ETHNICITY_WEIGHTS),
    "autism_severity": list(DEMOGRAPHIC_SEVERITY_WEIGHTS),
    "verbal_status": list(DEMOGRAPHIC_VERBAL_WEIGHTS),
    "comorbidity": list(DEMOGRAPHIC_COMORBIDITY_WEIGHTS),
}


def _banner(title: str) -> None:
    console.print(Panel.fit(f"[bold cyan]{title}[/bold cyan]", border_style="cyan"))


def _prompt_age(n_users: int) -> FieldSpec:
    console.print(
        f"\n[bold]age[/bold] (range {AGE_MIN}-{AGE_MAX})"
    )
    mode = Prompt.ask(
        "  mode",
        choices=["random", "fixed"],
        default="random",
    )
    if mode == "random":
        return "random"
    value = IntPrompt.ask("  age for all users", default=8)
    if value < AGE_MIN or value > AGE_MAX:
        console.print(f"[red]age must be in [{AGE_MIN}, {AGE_MAX}]; using random[/red]")
        return "random"
    return value


def _prompt_mix_counts(field: str, choices: list[str], n_users: int) -> dict[str, int]:
    console.print(
        f"  enter counts for each category (must sum to {n_users}):"
    )
    counts: dict[str, int] = {}
    remaining = n_users
    for i, cat in enumerate(choices):
        is_last = i == len(choices) - 1
        if is_last:
            counts[cat] = remaining
            console.print(f"    {cat}: [dim]{remaining} (auto - remaining)[/dim]")
            break
        value = IntPrompt.ask(
            f"    {cat} (remaining {remaining})",
            default=0,
        )
        value = max(0, min(value, remaining))
        counts[cat] = value
        remaining -= value
    return counts


def _prompt_categorical(field: str, n_users: int) -> FieldSpec:
    choices = FIELD_CHOICES[field]
    console.print(f"\n[bold]{field}[/bold] choices: {', '.join(choices)}")
    options = ["random", "fixed"] + (["mix"] if n_users > 1 else [])
    mode = Prompt.ask(
        "  mode",
        choices=options,
        default="random",
    )
    if mode == "random":
        return "random"
    if mode == "fixed":
        value = Prompt.ask(
            "  value for all users",
            choices=choices,
            default=choices[0],
        )
        return value
    return _prompt_mix_counts(field, choices, n_users)


def _prompt_demographics(n_users: int) -> DemographicsConfig:
    _banner("Demographics (per-field: random / fixed / mix)")
    console.print(
        f"[dim]n_users = {n_users}. For mix, counts must sum to n_users.[/dim]"
    )
    age = _prompt_age(n_users)
    gender = _prompt_categorical("gender", n_users)
    ethnicity = _prompt_categorical("ethnicity", n_users)
    autism_severity = _prompt_categorical("autism_severity", n_users)
    verbal_status = _prompt_categorical("verbal_status", n_users)
    comorbidity = _prompt_categorical("comorbidity", n_users)
    return DemographicsConfig(
        age=age,
        gender=gender,
        ethnicity=ethnicity,
        autism_severity=autism_severity,
        verbal_status=verbal_status,
        comorbidity=comorbidity,
    )


def _prompt_events_per_user() -> int | str:
    raw = Prompt.ask(
        "Events per user (integer or 'random')",
        default="6",
    ).strip().lower()
    if raw == "random":
        return "random"
    try:
        return int(raw)
    except ValueError:
        console.print("[yellow]Invalid; falling back to 6.[/yellow]")
        return 6


def _do_create() -> tuple[str, Path, list[PipelinePacket]] | None:
    _banner("M1 | Create new dataset (simulated -> M2)")
    source = Prompt.ask(
        "Source",
        choices=["simulated", "device"],
        default="simulated",
    )
    if source == "device":
        console.print("[yellow]device source is not yet implemented.[/yellow]")
        return None

    annotated = Confirm.ask("Annotated (with event labels)?", default=True)
    n_users = IntPrompt.ask("n_users", default=2)
    duration_s = IntPrompt.ask("duration (seconds)", default=240)
    seed = IntPrompt.ask("seed", default=42)
    noise_profile = Prompt.ask(
        "noise_profile",
        choices=["clean", "typical", "noisy"],
        default="typical",
    )
    events_per_user = _prompt_events_per_user()
    demographics = _prompt_demographics(n_users)

    console.print("\n[cyan]Running M1 create -> M2 simulator...[/cyan]")
    run_id, folder, packets = create_from_source.run(
        source=source,
        annotated=annotated,
        n_users=n_users,
        duration_s=duration_s,
        seed=seed,
        output_dir=DEFAULT_RUNS_ROOT,
        events_per_user=events_per_user,
        noise_profile=noise_profile,
        demographics=demographics,
    )
    _print_run_summary(run_id, folder, packets)
    return run_id, folder, packets


def _do_import() -> tuple[str, Path, list[PipelinePacket]] | None:
    _banner("M1 | Import existing run")
    runs = import_dataset.list_runs(root=DEFAULT_RUNS_ROOT)
    if not runs:
        console.print(f"[yellow]No runs found under {DEFAULT_RUNS_ROOT}.[/yellow]")
        return None
    table = Table(title="Available runs")
    table.add_column("#", justify="right")
    table.add_column("run_id")
    for i, rid in enumerate(runs, 1):
        table.add_row(str(i), rid)
    console.print(table)
    idx = IntPrompt.ask("Pick a run (#)", default=len(runs))
    if idx < 1 or idx > len(runs):
        console.print("[red]Index out of range.[/red]")
        return None
    run_id = runs[idx - 1]
    packets = import_dataset.from_run(run_id, root=DEFAULT_RUNS_ROOT)
    folder = DEFAULT_RUNS_ROOT / run_id
    _print_run_summary(run_id, folder, packets)
    return run_id, folder, packets


def _print_run_summary(
    run_id: str, folder: Path, packets: list[PipelinePacket]
) -> None:
    console.print()
    console.print(Panel.fit(
        f"[bold green]run_id:[/bold green] {run_id}\n"
        f"[bold green]folder:[/bold green] {folder}\n"
        f"[bold green]n_packets:[/bold green] {len(packets)}",
        title="Acquisition complete",
        border_style="green",
    ))
    table = Table(title="Packets")
    table.add_column("user_id")
    table.add_column("signals")
    table.add_column("annotated")
    table.add_column("labels")
    for p in packets:
        labels = (
            ", ".join(sorted(p.combined["target_label"].unique().tolist()))
            if p.is_annotated
            else "-"
        )
        table.add_row(
            p.user_id,
            ", ".join(p.signals),
            "yes" if p.is_annotated else "no",
            labels,
        )
    console.print(table)


def _render_plots(folder: Path, packets: list[PipelinePacket]) -> None:
    console.print("\n[cyan]Rendering inspection plots...[/cyan]")
    plots_folder = plot_run(packets, folder)
    png_files = sorted(plots_folder.glob("*.png"))
    console.print(
        Panel.fit(
            f"[bold green]plots folder:[/bold green] {plots_folder}\n"
            f"[bold green]files:[/bold green]\n  "
            + "\n  ".join(p.name for p in png_files),
            title="Inspection plots",
            border_style="green",
        )
    )


def _post_acquisition_menu(
    run_id: str, folder: Path, packets: list[PipelinePacket]
) -> None:
    while True:
        console.print()
        _banner("What next?")
        choice = Prompt.ask(
            "1) Inspect signals (render plots)   "
            "2) Continue to Annotation (M3)   "
            "3) Quit",
            choices=["1", "2", "3"],
            default="1",
        )
        if choice == "1":
            _render_plots(folder, packets)
            continue
        if choice == "2":
            console.print(
                Panel.fit(
                    f"[yellow]M3 Annotation module is not yet implemented.[/yellow]\n"
                    f"When it ships, it will accept run_id=[bold]{run_id}[/bold] as input.",
                    border_style="yellow",
                )
            )
        break
    console.print("[dim]bye.[/dim]")


def main() -> None:
    _banner("Autistic Children | Behavioural Analysis Pipeline | run_M1")
    mode = Prompt.ask(
        "Pick an M1 mode: 1) create new dataset   2) import existing run",
        choices=["1", "2"],
        default="1",
    )
    result = _do_create() if mode == "1" else _do_import()
    if result is None:
        return
    run_id, folder, packets = result
    _post_acquisition_menu(run_id, folder, packets)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted.[/dim]")
