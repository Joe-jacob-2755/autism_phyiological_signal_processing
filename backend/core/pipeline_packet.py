"""V2 inter-module data contract.

Every packet carries provenance (source_type, user/session IDs) so downstream
modules never branch on "simulated vs real" — they only read the packet.
"""
from __future__ import annotations

from enum import StrEnum
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class SourceType(StrEnum):
    SIMULATED = "simulated"
    DEVICE = "device"
    REPLAY = "replay"
    IMPORT = "import"


class PipelinePacket(BaseModel):
    """Standardised inter-module data contract."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    signals: dict[str, pd.DataFrame] = Field(
        ..., description="Per-signal DataFrames keyed by signal name."
    )
    combined: pd.DataFrame = Field(
        ..., description="All channels resampled to 64 Hz with a shared timestamp column."
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    source_type: SourceType
    is_annotated: bool
    session_id: str
    user_id: str
