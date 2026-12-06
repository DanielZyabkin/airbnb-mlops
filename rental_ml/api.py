"""HTTP API для прогноза цены за ночь."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from catboost import CatBoostRegressor
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from rental_ml.artifacts import load_pipeline


class RentalInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1, description="Максимальное число гостей")
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: int = Field(ge=1)
    neighbourhood_cleansed: str = Field(min_length=1, description="Район Лондона")
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class RentalPrediction(BaseModel):
    predicted_nightly_price_gbp: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "artifacts/model.pkl"))
    pipeline = load_pipeline(path)
    regressor = pipeline.named_steps.get("regressor")
    fitted_model = getattr(regressor, "regressor_", None)
    if not isinstance(fitted_model, (CatBoostRegressor, RandomForestRegressor)):
        raise ValueError("Артефакт должен содержать обученный CatBoost или Random Forest")
    if list(pipeline.feature_names_in_) != list(RentalInput.model_fields):
        raise ValueError("Схема входов модели не совпадает со схемой лондонских объявлений")
    yield {"pipeline": pipeline}


app = FastAPI(title="Прогноз цены Airbnb в Лондоне", version="2.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ready"}


@app.post("/predict")
def predict(rental: RentalInput, request: Request) -> RentalPrediction:
    pipeline: Pipeline = request.state.pipeline
    features = pd.DataFrame([rental.model_dump(exclude_none=True)], columns=list(RentalInput.model_fields))
    prediction = pipeline.predict(features)[0]
    return RentalPrediction(predicted_nightly_price_gbp=round(float(prediction), 2))
