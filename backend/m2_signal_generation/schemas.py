"""Request/response models for the M2 FastAPI router."""
from __future__ import annotations

from typing import Literal

from core.demographics import DemographicsConfig
from pydantic import BaseModel, ConfigDict, Field


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    annotated: bool = True
    n_users: int = 2
    duration_s: int = 240
    seed: int = 42
    noise_profile: Literal["clean", "typical", "noisy"] = "typical"
    events_per_user: int | Literal["random"] = 6
    demographics: DemographicsConfig = Field(
        default_factory=DemographicsConfig
    )


class PreviewRequest(BaseModel):
    emotion: str
    duration_s: int = 30
    seed: int = 42
    noise_profile: Literal["clean", "typical", "noisy"] = "typical"


class UserSummary(BaseModel):
    user_id: str
    age: int
    gender: str
    ethnicity: str
    autism_severity: str
    verbal_status: str
    comorbidity: bool
    n_events: int


class GenerationResponse(BaseModel):
    run_id: str
    output_dir: str
    n_packets: int
    users: list[UserSummary]
    message: str
