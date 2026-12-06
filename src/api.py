"""FastAPI загружает готовый Pipeline при старте; обучение здесь отсутствует."""
import os
from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from src.model import CATEGORICAL, FEATURES, load_pipeline


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=0)
    neighbourhood_cleansed: str | None = None
    property_type: str | None = None
    room_type: str | None = None


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instances: Annotated[list[Listing], Field(min_length=1, max_length=1000)]


class PredictionResponse(BaseModel):
    predictions: list[float]


def create_app(model_path=None):
    @asynccontextmanager
    async def lifespan(app):
        path = model_path or os.getenv("MODEL_PATH", "artifacts/model.pkl")
        app.state.model = load_pipeline(path)
        yield
        del app.state.model

    application = FastAPI(title="Inside Airbnb price prediction", lifespan=lifespan)

    @application.get("/health")
    def health():
        return {"status": "ok"}

    @application.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        frame = pd.DataFrame([item.model_dump() for item in payload.instances], columns=FEATURES)
        for column in CATEGORICAL:
            frame[column] = frame[column].astype(object).where(frame[column].notna(), np.nan)
        prediction = request.app.state.model.predict(frame)
        if not np.isfinite(prediction).all():
            raise HTTPException(status_code=500, detail="Модель вернула некорректный прогноз")
        return PredictionResponse(predictions=prediction.tolist())

    return application


app = create_app()
