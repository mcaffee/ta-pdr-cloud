from __future__ import annotations

import logging

from model.config import WORKSTEPS
from model.predict import Predictor
from service.schemas import PredictionResponse, StepPrediction

logger = logging.getLogger(__name__)


class PredictionService:
    """The model is light-weight so we don't we could in theory serve it right
    from the worker: 8 workers, each holding ~20 MB model, responds in ~20 ms.
    =~ 400 RPS on one pod. Of coarse you can have more with Triton, but it
    looks like an overkill at the moment.
    """
    def __init__(self) -> None:
        self._predictor: Predictor | None = None

    @property
    def is_ready(self) -> bool:
        return self._predictor is not None

    def load_model(self) -> None:
        self._predictor = Predictor()
        logger.info("Model loaded successfully.")

    def unload_model(self) -> None:
        self._predictor = None

    def predict(self, order_input: dict) -> PredictionResponse:
        if self._predictor is None:
            raise RuntimeError("Model not loaded.")

        raw = self._predictor.predict_single(order_input)

        steps = [
            StepPrediction(
                step=step,
                predicted_hours=round(raw.get(step, 0.0), 2),
                is_needed=raw.get(step, 0.0) > 0,
            )
            for step in WORKSTEPS
        ]
        total = sum(s.predicted_hours for s in steps)

        return PredictionResponse(
            predictions=steps,
            total_predicted_hours=round(total, 2),
        )
