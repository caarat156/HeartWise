from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .prediction import (
    DEFAULT_MODEL_URI,
    load_registered_model,
    predict_heart_disease_probability,
)

logger = logging.getLogger("heartwise.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"
DISCLAIMER = (
    "HeartWise is an educational simulator. This estimate is not a diagnosis or "
    "medical advice; consult a healthcare professional about your health."
)


class PredictionRequest(BaseModel):
    """The nine user-provided features. Upper bounds only reject obvious typos."""

    model_config = ConfigDict(extra="forbid", strict=True)

    Age: int = Field(gt=0, le=120)
    Sex: Literal["F", "M"]
    ChestPainType: Literal["ASY", "ATA", "NAP", "TA"]
    RestingBP: int = Field(gt=0, le=300)
    Cholesterol: float | None = Field(default=None, ge=0, le=1000)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["LVH", "Normal", "ST"]
    MaxHR: int = Field(gt=0, le=250)
    ExerciseAngina: Literal["N", "Y"]


class PredictionResponse(BaseModel):
    heart_disease_probability: float
    disclaimer: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_uri = os.environ.get("HEARTWISE_MODEL_URI", DEFAULT_MODEL_URI)
    app.state.model = None
    app.state.model_error = None
    try:
        app.state.model = load_registered_model(model_uri)
        logger.info("Loaded model %s", model_uri)
    except Exception as error:  # keep serving so /health can explain the problem
        app.state.model_error = f"{type(error).__name__}: {error}"
        logger.error("Could not load model %s: %s", model_uri, app.state.model_error)
    yield


app = FastAPI(
    title="HeartWise",
    description="Educational heart-disease risk simulator. Not a diagnostic tool.",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request) -> dict[str, object]:
    return {
        "status": "ok" if request.app.state.model is not None else "model_unavailable",
        "model_loaded": request.app.state.model is not None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    model = request.app.state.model
    if model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "The prediction model is not loaded. Run notebooks/03_modeling.ipynb "
                "to register it, then restart the API."
            ),
        )
    try:
        probability = predict_heart_disease_probability(model, payload.model_dump())
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return PredictionResponse(
        heart_disease_probability=probability, disclaimer=DISCLAIMER
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
