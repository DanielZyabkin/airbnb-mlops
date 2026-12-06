"""HTTP API для прогноза месячной аренды."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from rental_ml.artifacts import load_pipeline


class RentalInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    area: float = Field(gt=0, description="Площадь в м²")
    rooms: int = Field(ge=0, description="Число комнат")
    bathroom: int = Field(ge=0, description="Число ванных")
    parking_spaces: int = Field(ge=0)
    floor: int | None = Field(default=None, description="Этаж, если известен")
    city: str = Field(min_length=1)
    pets_allowed: bool
    furnished: bool


class RentalPrediction(BaseModel):
    predicted_monthly_rent_brl: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    pipeline = load_pipeline(path)
    yield {"pipeline": pipeline}


app = FastAPI(title="Прогноз аренды жилья", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/predict")
def predict(rental: RentalInput, request: Request) -> RentalPrediction:
    pipeline: Pipeline = request.state.pipeline
    features = pd.DataFrame([rental.model_dump()])
    prediction = pipeline.predict(features)[0]
    return RentalPrediction(predicted_monthly_rent_brl=round(float(prediction), 2))
