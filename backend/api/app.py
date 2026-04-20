"""FastAPI application factory."""
from __future__ import annotations

from fastapi import FastAPI
from m1_data_acquisition.router import router as m1_router
from m2_signal_generation.router import router as m2_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="Autistic Children: Behavioural Analysis and Prediction API",
        version="2.0.0",
    )
    app.include_router(m1_router)
    app.include_router(m2_router)
    return app


app = create_app()
