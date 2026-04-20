"""Mode 2 — import packets from a previous run id or filesystem path.

Disk layout produced by the exporter:
    <root>/<run_id>/<user_id>/
        EDA.csv, BVP.csv, IBI.csv, ST.csv, ACC.csv
        combined.csv
        metadata.json

`is_annotated` is inferred from the presence of a `target_label` column
in the combined frame, so importing is symmetric with exporting whether
or not the original run was annotated.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from core.pipeline_packet import PipelinePacket, SourceType

DEFAULT_RUNS_ROOT = Path("data/runs")
SIGNAL_FILES = ("EDA", "BVP", "IBI", "ST", "ACC")


def _load_user_packet(user_folder: Path) -> PipelinePacket:
    metadata_path = user_folder / "metadata.json"
    combined_path = user_folder / "combined.csv"
    if not metadata_path.exists() or not combined_path.exists():
        raise FileNotFoundError(
            f"{user_folder} is missing metadata.json or combined.csv"
        )

    metadata = json.loads(metadata_path.read_text())
    combined = pd.read_csv(combined_path)

    signals: dict[str, pd.DataFrame] = {}
    for name in SIGNAL_FILES:
        csv_path = user_folder / f"{name}.csv"
        if csv_path.exists():
            signals[name] = pd.read_csv(csv_path)

    is_annotated = "target_label" in combined.columns
    user_id = metadata.get("user_id", user_folder.name)
    session_id = metadata.get("session_id", f"SES-{user_id}")

    return PipelinePacket(
        signals=signals,
        combined=combined,
        metadata=metadata,
        source_type=SourceType.IMPORT,
        is_annotated=is_annotated,
        session_id=session_id,
        user_id=user_id,
    )


def from_run(run_id: str, root: Path = DEFAULT_RUNS_ROOT) -> list[PipelinePacket]:
    run_dir = Path(root) / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run folder not found: {run_dir}")
    return from_path(run_dir)


def from_path(path: Path) -> list[PipelinePacket]:
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"not a directory: {path}")

    # Only user packet folders have a metadata.json. This skips sibling
    # folders like `plots/` that may live alongside user data.
    user_folders = sorted(
        p for p in path.iterdir() if p.is_dir() and (p / "metadata.json").exists()
    )
    if not user_folders:
        raise ValueError(f"no user folders found under {path}")

    return [_load_user_packet(folder) for folder in user_folders]


def list_runs(root: Path = DEFAULT_RUNS_ROOT) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("RUN-"))
