from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .prediction import (
    ProbabilisticModel,
    load_registered_model,
    predict_heart_disease_probability,
)

DEFAULT_MODEL_URI = "models:/HeartWiseRiskModel/1"
STATIC_DIRECTORY = Path(__file__).with_name("static")
EDUCATIONAL_DISCLAIMER = (
    "Educational demonstration only. This estimate is not a diagnosis or "
    "medical advice and must not be used to make medical decisions."
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    Age: Annotated[int, Field(gt=0)]
    Sex: Literal["F", "M"]
    ChestPainType: Literal["ASY", "ATA", "NAP", "TA"]
    RestingBP: Annotated[int, Field(gt=0)]
    Cholesterol: Annotated[int, Field(ge=0)] | None = None
    FastingBS: Annotated[int, Field(ge=0, le=1)]
    RestingECG: Literal["LVH", "Normal", "ST"]
    MaxHR: Annotated[int, Field(gt=0)]
    ExerciseAngina: Literal["N", "Y"]


class PredictionResponse(BaseModel):
    heart_disease_probability: float
    disclaimer: str = EDUCATIONAL_DISCLAIMER


def create_app(
    model: ProbabilisticModel | None = None,
    model_uri: str | None = None,
    tracking_uri: str | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if model is not None:
            app.state.model = model
        else:
            configured_model_uri = model_uri
            if configured_model_uri is None:
                configured_model_uri = os.environ.get(
                    "HEARTWISE_MODEL_URI", DEFAULT_MODEL_URI
                )
            if not configured_model_uri.strip():
                raise ValueError("HEARTWISE_MODEL_URI cannot be empty.")
            app.state.model = load_registered_model(
                configured_model_uri,
                tracking_uri=tracking_uri,
            )
        yield

    app = FastAPI(
        title="HeartWise educational prediction API",
        description=EDUCATIONAL_DISCLAIMER,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.mount(
        "/static",
        StaticFiles(directory=STATIC_DIRECTORY),
        name="static",
    )

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC_DIRECTORY / "index.html")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(
        payload: PredictionRequest,
        request: Request,
    ) -> PredictionResponse:
        probability = predict_heart_disease_probability(
            request.app.state.model,
            payload.model_dump(),
        )
        return PredictionResponse(heart_disease_probability=probability)

    return app


app = create_app()
