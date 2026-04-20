"""M2 Signal Generation configuration."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from core.demographics import DemographicsConfig
from pydantic import BaseModel, ConfigDict, Field

EventsPerUserSpec = int | Literal["random"]


class SimulationConfig(BaseModel):
    """Configuration for the synthetic signal-generation engine."""

    model_config = ConfigDict(extra="forbid")

    n_users: int = 2
    duration_s: int = 240
    seed: int = 42
    annotated: bool = True
    noise_profile: Literal["clean", "typical", "noisy"] = "typical"
    events_per_user: EventsPerUserSpec = 6
    demographics: DemographicsConfig = Field(
        default_factory=DemographicsConfig
    )
    output_dir: Path = Field(default=Path("data/runs"))
