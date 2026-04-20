"""Request/response models for the M1 FastAPI router."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class CreateRequest(BaseModel):
    source: Literal["simulated", "device"] = "simulated"
    annotated: bool = False
    n_users: int = 2
    duration_s: int = 240
    seed: int = 42


class ImportRunRequest(BaseModel):
    run_id: str


class ImportPathRequest(BaseModel):
    path: Path


class LiveStartRequest(BaseModel):
    source: Literal["device", "replay"] = "device"
    duration_s: int = 300
    annotated: bool = False
    run_id: str | None = None


class AcquisitionResponse(BaseModel):
    run_id: str
    n_packets: int
    message: str
