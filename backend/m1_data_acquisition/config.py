"""M1 Data Acquisition configuration."""
from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class M1Config(BaseModel):
    """Configuration for the data-acquisition module."""

    output_dir: Path = Field(default=Path("data/runs"))
    default_duration_s: int = 240
    default_n_users: int = 2
    default_seed: int = 42
