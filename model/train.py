"""Training script with cross-validation and CometML experiment tracking.

Usage:
    python -m model.train                          # without CometML
    python -m model.train --comet                  # with CometML logging
    python -m model.train --comet --cv-only        # evaluation only, no final model
"""

from __future__ import annotations

import argparse
import logging
import os

from comet_ml import Experiment
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import KFold


from model.config import (
    DATA_FILE,
    MODEL_DIR,
    RANDOM_STATE,
    WORKSTEPS,
)
from model.features import FeaturePipeline, build_targets, load_orders
from model.model import HurdleModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

N_FOLDS = 5


# ------------------------------------------------------------------
# Evaluation helpers
# ------------------------------------------------------------------

def evaluate(
    model: HurdleModel,
    X: pd.DataFrame,
    Y_cls: pd.DataFrame,
    Y_reg: pd.DataFrame,
) -> dict[str, float]:
    """Compute per-step and aggregate metrics."""
    preds = model.predict(X)
    pred_cls = (preds > 0).astype(int)

    metrics: dict[str, float] = {}

    step_maes: list[float] = []
    step_f1s: list[float] = []

    for step in WORKSTEPS:
        y_true_bin = Y_cls[step].values
        y_pred_bin = pred_cls[step].values
        y_true_time = Y_reg[step].values
        y_pred_time = preds[step].values

        f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
        prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
        rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)
        mae = mean_absolute_error(y_true_time, y_pred_time)

        # MAE only on positive samples (where step was actually needed)
        pos_mask = y_true_bin == 1
        mae_pos = (
            mean_absolute_error(y_true_time[pos_mask], y_pred_time[pos_mask])
            if pos_mask.any()
            else 0.0
        )

        mean_pos = float(y_true_time[pos_mask].mean()) if pos_mask.any() else 1.0
        nmae = mae_pos / max(mean_pos, 1e-6)

        metrics[f"{step}/f1"] = f1
        metrics[f"{step}/precision"] = prec
        metrics[f"{step}/recall"] = rec
        metrics[f"{step}/mae"] = mae
        metrics[f"{step}/mae_positive"] = mae_pos
        metrics[f"{step}/nmae"] = nmae

        step_maes.append(mae)
        step_f1s.append(f1)

    metrics["overall/mean_f1"] = float(np.mean(step_f1s))
    metrics["overall/mean_mae"] = float(np.mean(step_maes))
    metrics["overall/total_mae"] = mean_absolute_error(
        Y_reg.values.ravel(), preds.values.ravel()
    )

    return metrics


# ------------------------------------------------------------------
# Cross-validation
# ------------------------------------------------------------------

def cross_validate(
    orders: list[dict],
    Y_reg: pd.DataFrame,
    Y_cls: pd.DataFrame,
) -> dict[str, float]:
    """Run K-fold CV returning averaged metrics."""
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_metrics: list[dict[str, float]] = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(orders)):
        logger.info("=== Fold %d/%d ===", fold_idx + 1, N_FOLDS)

        train_orders = [orders[i] for i in train_idx]
        val_orders = [orders[i] for i in val_idx]

        pipeline = FeaturePipeline()
        X_train = pipeline.fit_transform(train_orders)
        X_val = pipeline.transform(val_orders)

        Y_cls_train = Y_cls.iloc[train_idx].reset_index(drop=True)
        Y_reg_train = Y_reg.iloc[train_idx].reset_index(drop=True)
        Y_cls_val = Y_cls.iloc[val_idx].reset_index(drop=True)
        Y_reg_val = Y_reg.iloc[val_idx].reset_index(drop=True)

        model = HurdleModel()
        model.fit(X_train, Y_cls_train, Y_reg_train)

        m = evaluate(model, X_val, Y_cls_val, Y_reg_val)
        fold_metrics.append(m)

        logger.info(
            "  Fold %d  mean_f1=%.3f  mean_mae=%.3f",
            fold_idx + 1, m["overall/mean_f1"], m["overall/mean_mae"],
        )

    avg: dict[str, float] = {}
    for key in fold_metrics[0]:
        vals = [fm[key] for fm in fold_metrics]
        avg[key] = float(np.mean(vals))
        avg[f"{key}_std"] = float(np.std(vals))

    return avg


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train hurdle model")
    parser.add_argument("--comet", action="store_true", help="Log to CometML")
    parser.add_argument(
        "--cv-only",
        action="store_true",
        help="Run cross-validation only, skip final model training",
    )
    args = parser.parse_args()

    experiment = None
    if args.comet:
        experiment = Experiment(project_name="pdr-repair-prediction", api_key=os.getenv('COMET_API_KEY', None))
        experiment.log_parameters({
            "n_folds": N_FOLDS,
            "random_state": RANDOM_STATE,
        })

    # Load data
    logger.info("Loading data from %s", DATA_FILE)
    orders = load_orders(DATA_FILE)
    Y_reg, Y_cls = build_targets(orders)
    logger.info("Loaded %d orders", len(orders))

    # Cross-validation
    logger.info("Running %d-fold cross-validation...", N_FOLDS)
    cv_metrics = cross_validate(orders, Y_reg, Y_cls)

    logger.info("Cross-validation results (mean +- std)")
    for step in WORKSTEPS:
        f1 = cv_metrics[f"{step}/f1"]
        f1_std = cv_metrics[f"{step}/f1_std"]
        mae = cv_metrics[f"{step}/mae"]
        mae_std = cv_metrics[f"{step}/mae_std"]
        logger.info("  %-22s  F1=%.3f+-%.3f  MAE=%.3f+-%.3f", step, f1, f1_std, mae, mae_std)

    logger.info(
        "OVERALL: mean_f1=%.3f±%.3f  mean_mae=%.3f+-%.3f",
        cv_metrics["overall/mean_f1"],
        cv_metrics["overall/mean_f1_std"],
        cv_metrics["overall/mean_mae"],
        cv_metrics["overall/mean_mae_std"],
    )

    if experiment:
        for key, val in cv_metrics.items():
            experiment.log_metric(f"cv/{key}", val)

    if args.cv_only:
        logger.info("--cv-only set, skipping final model training.")
        if experiment:
            experiment.end()
        return

    # Train final model on full data
    logger.info("Training final model on all %d orders...", len(orders))
    pipeline = FeaturePipeline()
    X = pipeline.fit_transform(orders)
    model = HurdleModel()
    train_meta = model.fit(X, Y_cls, Y_reg)

    if experiment:
        experiment.log_metrics(
            {f"train/{k}/n_positive": v["n_positive"] for k, v in train_meta.items()}
        )

    # Save artifacts
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "hurdle_model.joblib"
    pipeline_path = MODEL_DIR / "feature_pipeline.joblib"

    model.save(model_path)
    joblib.dump(pipeline, pipeline_path)
    logger.info("Feature pipeline saved to %s", pipeline_path)

    if experiment:
        experiment.log_model("hurdle_model", model_path)
        experiment.log_model("feature_pipeline", pipeline_path)
        experiment.end()

    logger.info("Done")


if __name__ == "__main__":
    main()
