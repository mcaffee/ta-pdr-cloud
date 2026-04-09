"""Hurdle model for vehicle repair work-step prediction.

For each of the 14 work steps the model has two stages:

1. **Classifier** — predicts whether the step is needed (binary).
2. **Regressor** — predicts the time required (trained only on samples
   where the step was actually performed).

When too few positive samples exist for a reliable regressor the model
falls back to the median observed time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from model.config import (
    CLF_PARAMS,
    MIN_SAMPLES_FOR_REGRESSION,
    PAINTING_STEPS,
    REG_PARAMS,
    WORKSTEPS,
)

logger = logging.getLogger(__name__)


@dataclass
class StepModel:
    """Container for a single work-step's classifier + regressor."""
    classifier: lgb.LGBMClassifier | None = None
    regressor: lgb.LGBMRegressor | None = None
    median_fallback: float = 0.0
    use_fallback: bool = False
    n_positive_train: int = 0


class HurdleModel:
    """Multi-step hurdle model for repair time prediction."""

    def __init__(self):
        self.steps: dict[str, StepModel] = {}
        self.painting_classifier: lgb.LGBMClassifier | None = None

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        Y_cls: pd.DataFrame,
        Y_reg: pd.DataFrame,
    ) -> dict[str, dict[str, Any]]:
        """Train all classifiers and regressors.

        Returns a metrics dict keyed by step name for logging.
        """
        metrics: dict[str, dict[str, Any]] = {}

        # Shared painting classifier (the three painting steps are ~0.97 corr.)
        y_painting = Y_cls[PAINTING_STEPS].max(axis=1)
        self.painting_classifier = lgb.LGBMClassifier(**CLF_PARAMS)
        self.painting_classifier.fit(X, y_painting)

        for step in WORKSTEPS:
            sm = StepModel()
            y_bin = Y_cls[step]
            y_time = Y_reg[step]

            # --- Classifier ---
            if step in PAINTING_STEPS:
                sm.classifier = None  # use shared painting_classifier
            else:
                sm.classifier = lgb.LGBMClassifier(**CLF_PARAMS)
                sm.classifier.fit(X, y_bin)

            # --- Regressor ---
            mask = y_bin == 1
            sm.n_positive_train = int(mask.sum())
            sm.median_fallback = float(y_time[mask].median()) if mask.any() else 0.0

            if sm.n_positive_train < MIN_SAMPLES_FOR_REGRESSION:
                sm.use_fallback = True
                logger.warning(
                    "%s: only %d positive samples → median fallback (%.2f)",
                    step, sm.n_positive_train, sm.median_fallback,
                )
            else:
                sm.use_fallback = False
                sm.regressor = lgb.LGBMRegressor(**REG_PARAMS)
                sm.regressor.fit(
                    X[mask],
                    np.log1p(y_time[mask]),  # log-transform target
                )

            self.steps[step] = sm
            metrics[step] = {
                "n_positive": sm.n_positive_train,
                "use_fallback": sm.use_fallback,
                "median_fallback": sm.median_fallback,
            }

        return metrics

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict work-step times for each row in X."""
        results = {}
        painting_pred = (
            self.painting_classifier.predict(X)
            if self.painting_classifier
            else np.ones(len(X))
        )

        for step in WORKSTEPS:
            sm = self.steps[step]

            # Stage 1: is the step needed?
            if step in PAINTING_STEPS:
                is_needed = painting_pred.astype(bool)
            else:
                assert sm.classifier is not None
                is_needed = sm.classifier.predict(X).astype(bool)

            # Stage 2: predicted time
            times = np.zeros(len(X))
            if is_needed.any():
                if sm.use_fallback:
                    times[is_needed] = sm.median_fallback
                else:
                    assert sm.regressor is not None
                    log_pred = sm.regressor.predict(X[is_needed])
                    times[is_needed] = np.expm1(log_pred).clip(min=0)

            results[step] = times

        return pd.DataFrame(results, index=X.index)

    def predict_single(self, x_row: pd.DataFrame) -> dict[str, float]:
        """Convenience: predict for a single order, return dict."""
        df = self.predict(x_row)
        return df.iloc[0].to_dict()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        joblib.dump(self, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "HurdleModel":
        model = joblib.load(path)
        assert isinstance(model, cls)
        return model
