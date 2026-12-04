"""REST API that scores a crash report with the trained LightGBM model.

    uvicorn api:app --port 8000          interactive docs: http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.inference import CollisionModel

MODEL_DIR = os.getenv("MODEL_DIR", "model")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = CollisionModel(MODEL_DIR)       # loaded once, when the server starts
    yield


app = FastAPI(
    title="NYC Crash Severity API",
    version="1.0",
    lifespan=lifespan,
    description="Estimates the probability that a reported NYC crash injured or killed someone, "
                "using a LightGBM model trained on 2.1M crashes (2012-2024) and tested on 2025-2026.",
)


class CrashReport(BaseModel):
    crash_datetime: datetime = Field(description="When the crash happened")
    borough: str | None = Field(None, description="BRONX, BROOKLYN, MANHATTAN, QUEENS or STATEN ISLAND")
    latitude: float | None = None
    longitude: float | None = None
    on_street_name: str | None = None
    vehicle_types: list[str] = Field(default_factory=list, max_length=5,
                                     description="Up to 5 vehicle types, as written in NYC crash reports")
    contributing_factor_1: str | None = None
    contributing_factor_2: str | None = None

    model_config = {"json_schema_extra": {"examples": [{
        "crash_datetime": "2026-11-20T23:30:00",
        "borough": "BROOKLYN",
        "latitude": 40.6782,
        "longitude": -73.9442,
        "on_street_name": "ATLANTIC AVENUE",
        "vehicle_types": ["Sedan", "E-Bike"],
        "contributing_factor_1": "Driver Inattention/Distraction",
        "contributing_factor_2": "Unspecified",
    }]}}


class Prediction(BaseModel):
    probability_serious: float = Field(description="Probability that someone was injured or killed")
    high_recall_flag: bool = Field(description="Above the threshold that caught 82% of serious crashes in 2025-26")
    balanced_flag: bool = Field(description="Above the threshold with the best precision/recall balance")
    thresholds: dict[str, float]
    model_version: str


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": state["model"].metadata["version"]}


@app.get("/model")
def model_info() -> dict:
    """Test results, decision thresholds and the vehicle types and causes the model knows."""
    return state["model"].metadata


@app.post("/predict", response_model=Prediction)
def predict(report: CrashReport) -> Prediction:
    model = state["model"]
    try:
        p = model.predict(**report.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    t = model.metadata["thresholds"]
    return Prediction(
        probability_serious=round(p, 4),
        high_recall_flag=p >= t["high_recall"]["value"],
        balanced_flag=p >= t["balanced"]["value"],
        thresholds={name: round(v["value"], 4) for name, v in t.items()},
        model_version=model.metadata["version"],
    )