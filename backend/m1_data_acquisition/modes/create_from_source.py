"""Mode 1 — dispatch to M2 (simulated) or a physical device adapter.

M1 owns the run_id and the on-disk provenance stamp. When the source is
simulated, M1 constructs a SimulationConfig and delegates to M2's
SignalSimulator. The packets M2 returns already carry
SourceType.SIMULATED; M1 adds an `acquired_at` timestamp and the final
`run_id` to each packet's metadata so downstream modules have a full
provenance trail.
"""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from core.demographics import DemographicsConfig
from core.output_manager import new_run_id, run_folder
from core.pipeline_packet import PipelinePacket
from m2_signal_generation.config import SimulationConfig
from m2_signal_generation.exporter import export_packet
from m2_signal_generation.simulator import SignalSimulator


def run(
    source: str,
    annotated: bool,
    n_users: int,
    duration_s: int,
    seed: int,
    output_dir: Path,
    events_per_user: int | str = 6,
    noise_profile: str = "typical",
    demographics: DemographicsConfig | None = None,
) -> tuple[str, Path, list[PipelinePacket]]:
    """Acquire a dataset and return (run_id, run_folder, packets)."""
    if source == "simulated":
        cfg = SimulationConfig(
            n_users=n_users,
            duration_s=duration_s,
            seed=seed,
            annotated=annotated,
            noise_profile=noise_profile,  # type: ignore[arg-type]
            events_per_user=events_per_user,
            demographics=demographics or DemographicsConfig(),
            output_dir=output_dir,
        )
        packets = SignalSimulator(cfg).run()
    elif source == "device":
        raise NotImplementedError("device source not yet implemented")
    else:
        raise ValueError(f"unknown source {source!r}; expected 'simulated' or 'device'")

    run_id = new_run_id()
    folder = run_folder(output_dir, run_id)

    acquired_at = datetime.now(UTC).isoformat()
    for packet in packets:
        packet.metadata["run_id"] = run_id
        packet.metadata["acquired_at"] = acquired_at
        packet.metadata["acquisition_source"] = source
        export_packet(packet, folder)

    return run_id, folder, packets
