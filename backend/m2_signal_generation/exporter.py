"""CSV/JSON export helpers for generated packets.

Layout under the run folder:

    <run_folder>/
      <user_id>/
        EDA.csv
        BVP.csv
        IBI.csv
        ST.csv
        ACC.csv
        combined.csv
        metadata.json
"""
from __future__ import annotations

import json
from pathlib import Path

from core.pipeline_packet import PipelinePacket


def export_packet(packet: PipelinePacket, run_folder: Path) -> Path:
    user_folder = Path(run_folder) / packet.user_id
    user_folder.mkdir(parents=True, exist_ok=True)

    for name, df in packet.signals.items():
        df.to_csv(user_folder / f"{name}.csv", index=False)

    packet.combined.to_csv(user_folder / "combined.csv", index=False)

    meta = {
        "user_id": packet.user_id,
        "session_id": packet.session_id,
        "source_type": packet.source_type.value,
        "is_annotated": packet.is_annotated,
        **packet.metadata,
    }
    (user_folder / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    return user_folder
