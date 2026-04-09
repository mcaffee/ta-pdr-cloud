"""FastAPI service for repair time prediction.

Run:
    uvicorn service.app:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from service.prediction_service import PredictionService
from service.schemas import PredictionRequest, PredictionResponse

logger = logging.getLogger(__name__)

prediction_service = PredictionService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        prediction_service.load_model()
    except FileNotFoundError as exc:
        logger.error(
            "Model files not found. Run `python -m model.train` first. (%s)", exc
        )
    yield
    prediction_service.unload_model()


app = FastAPI(
    title="PDR Repair Time Predictor",
    description="Predicts required work steps and estimated time for vehicle repairs.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": prediction_service.is_ready}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    if not prediction_service.is_ready:
        raise HTTPException(503, "Model not loaded. Train the model first.")

    return prediction_service.predict(request.input.model_dump())


if __name__ == '__main__':
    import uvicorn

    uvicorn.run(
        'service.app:app',
        host='localhost',
        port=8000,
        reload=True,
        log_level='debug'
    )
