"""Mode 3 — live stream (device or replay of a stored run)."""
from __future__ import annotations

from core.pipeline_packet import PipelinePacket


def stream_device(duration_s: int, annotated: bool) -> list[PipelinePacket]:
    raise NotImplementedError("TODO: wire a device adapter and stream packets")


def replay_run(run_id: str) -> list[PipelinePacket]:
    raise NotImplementedError("TODO: stream a stored run at wall-clock pace")
