"""FastAPI endpoints for Module 2."""
from __future__ import annotations

from core.constants import (
    AGE_MAX,
    AGE_MIN,
    ALL_TARGETS,
    DEMOGRAPHIC_COMORBIDITY_WEIGHTS,
    DEMOGRAPHIC_ETHNICITY_WEIGHTS,
    DEMOGRAPHIC_GENDER_WEIGHTS,
    DEMOGRAPHIC_SEVERITY_WEIGHTS,
    DEMOGRAPHIC_VERBAL_WEIGHTS,
)
from core.output_manager import new_run_id, run_folder
from fastapi import APIRouter, HTTPException

from .config import SimulationConfig
from .exporter import export_packet
from .schemas import GenerateRequest, GenerationResponse, PreviewRequest, UserSummary
from .simulator import SignalSimulator

router = APIRouter(prefix="/api/v1/m2", tags=["m2-generation"])


@router.post("/generate", response_model=GenerationResponse)
def generate(request: GenerateRequest) -> GenerationResponse:
    cfg = SimulationConfig(
        n_users=request.n_users,
        duration_s=request.duration_s,
        seed=request.seed,
        annotated=request.annotated,
        noise_profile=request.noise_profile,
        events_per_user=request.events_per_user,
        demographics=request.demographics,
    )

    try:
        packets = SignalSimulator(cfg).run()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    run_id = new_run_id()
    folder = run_folder(cfg.output_dir, run_id)

    summaries: list[UserSummary] = []
    for packet in packets:
        export_packet(packet, folder)
        dem = packet.metadata["demographics"]
        summaries.append(
            UserSummary(
                user_id=dem["user_id"],
                age=dem["age"],
                gender=dem["gender"],
                ethnicity=dem["ethnicity"],
                autism_severity=dem["autism_severity"],
                verbal_status=dem["verbal_status"],
                comorbidity=dem["comorbidity"],
                n_events=len(packet.metadata.get("events", [])),
            )
        )

    return GenerationResponse(
        run_id=run_id,
        output_dir=str(folder),
        n_packets=len(packets),
        users=summaries,
        message=f"Generated {len(packets)} packet(s) for run {run_id}",
    )


@router.post("/preview")
def preview(request: PreviewRequest) -> dict:
    raise HTTPException(status_code=501, detail="TODO: m2.preview")


@router.get("/emotions")
def list_emotions() -> list[str]:
    return list(ALL_TARGETS)


@router.get("/profiles")
def list_profiles() -> dict:
    """Return the categorical options available for each demographic field."""
    return {
        "age": {"min": AGE_MIN, "max": AGE_MAX},
        "gender": list(DEMOGRAPHIC_GENDER_WEIGHTS.keys()),
        "ethnicity": list(DEMOGRAPHIC_ETHNICITY_WEIGHTS.keys()),
        "autism_severity": list(DEMOGRAPHIC_SEVERITY_WEIGHTS.keys()),
        "verbal_status": list(DEMOGRAPHIC_VERBAL_WEIGHTS.keys()),
        "comorbidity": list(DEMOGRAPHIC_COMORBIDITY_WEIGHTS.keys()),
    }


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "module": "m2"}
