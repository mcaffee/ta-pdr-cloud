"""Convenience wrapper for loading artefacts and running inference."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from model.config import MODEL_DIR
from model.features import FeaturePipeline
from model.model import HurdleModel


class Predictor:
    """Loads saved model + pipeline and predicts repair times."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        pipeline_path: str | Path | None = None,
    ):
        model_path = model_path or MODEL_DIR / "hurdle_model.joblib"
        pipeline_path = pipeline_path or MODEL_DIR / "feature_pipeline.joblib"

        self.model: HurdleModel = HurdleModel.load(str(model_path))
        self.pipeline: FeaturePipeline = joblib.load(str(pipeline_path))

    def predict(self, orders: list[dict]) -> pd.DataFrame:
        X = self.pipeline.transform(orders)
        return self.model.predict(X)

    def predict_single(self, order_input: dict) -> dict[str, float]:
        """Predict for a single order input dict (the 'input' part only).

        Returns a dict mapping work-step names to predicted hours.
        """
        wrapped = [{"input": order_input}]
        X = self.pipeline.transform(wrapped)
        return self.model.predict_single(X)
