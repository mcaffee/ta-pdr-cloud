from __future__ import annotations

from pydantic import BaseModel, Field


class CalculatedPosition(BaseModel):
    text: str = ""
    totalPrice: float = 0.0
    totalTime: float = 0.0
    genericCostCenter: str | None = None


class OrderInput(BaseModel):
    calculatedPositions: list[CalculatedPosition]
    make: str = "unknown"


class PredictionRequest(BaseModel):
    input: OrderInput = Field(..., alias="input")

    model_config = {"populate_by_name": True}


class StepPrediction(BaseModel):
    step: str
    predicted_hours: float
    is_needed: bool


class PredictionResponse(BaseModel):
    predictions: list[StepPrediction]
    total_predicted_hours: float
