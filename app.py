from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


class TrafficObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hour_of_day: int = Field(ge=0, le=23)
    day_type: Literal["weekday", "weekend"]
    rainfall_mm: float = Field(ge=0)
    vehicle_count: float = Field(ge=0)
    road_type: Literal["arterial", "highway", "residential"]
    signal_wait_seconds: float = Field(ge=0)


class CongestionPrediction(BaseModel):
    congestion_level: str


app = FastAPI(title="Traffic Congestion Classifier", version="1.0.0")


@lru_cache(maxsize=1)
def get_model():
    if not MODEL_PATH.is_file():
        raise HTTPException(status_code=503, detail="Trained model is not available.")
    return joblib.load(MODEL_PATH)


@app.get("/")
def status() -> dict[str, str]:
    return {"status": "Traffic congestion classifier is running"}


@app.post("/predict", response_model=CongestionPrediction)
def predict(observation: TrafficObservation) -> CongestionPrediction:
    features = pd.DataFrame([observation.model_dump()])
    prediction = get_model().predict(features)[0]
    return CongestionPrediction(congestion_level=str(prediction))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
