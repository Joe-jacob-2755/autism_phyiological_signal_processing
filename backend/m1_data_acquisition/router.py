"""FastAPI endpoints for Module 1."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from .modes import create_from_source, import_dataset
from .schemas import (
    AcquisitionResponse,
    CreateRequest,
    ImportPathRequest,
    ImportRunRequest,
    LiveStartRequest,
)

router = APIRouter(prefix="/api/v1/m1", tags=["m1-acquisition"])


@router.post("/create", response_model=AcquisitionResponse)
def create(request: CreateRequest) -> AcquisitionResponse:
    try:
        run_id, _, packets = create_from_source.run(
            source=request.source,
            annotated=request.annotated,
            n_users=request.n_users,
            duration_s=request.duration_s,
            seed=request.seed,
            output_dir=Path("data/runs"),
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return AcquisitionResponse(
        run_id=run_id,
        n_packets=len(packets),
        message=f"Acquired {len(packets)} packet(s) via source={request.source}",
    )


@router.get("/runs")
def list_runs() -> list[str]:
    return import_dataset.list_runs()


@router.post("/import/run", response_model=AcquisitionResponse)
def import_run(request: ImportRunRequest) -> AcquisitionResponse:
    try:
        packets = import_dataset.from_run(request.run_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AcquisitionResponse(
        run_id=request.run_id,
        n_packets=len(packets),
        message=f"Imported {len(packets)} packet(s) from {request.run_id}",
    )


@router.post("/import/filesystem", response_model=AcquisitionResponse)
def import_path(request: ImportPathRequest) -> AcquisitionResponse:
    try:
        packets = import_dataset.from_path(request.path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return AcquisitionResponse(
        run_id=str(request.path),
        n_packets=len(packets),
        message=f"Imported {len(packets)} packet(s) from {request.path}",
    )


@router.post("/live/start", response_model=AcquisitionResponse)
def live_start(request: LiveStartRequest) -> AcquisitionResponse:
    raise HTTPException(status_code=501, detail="TODO: m1.live_start")


@router.post("/live/stop")
def live_stop() -> dict:
    raise HTTPException(status_code=501, detail="TODO: m1.live_stop")


@router.get("/health")
def health() -> dict:
    return {"status": "ok", "module": "m1"}
