# PDR — Vehicle Repair Work-Step & Time Prediction

A machine-learning system that predicts **which work steps** a vehicle repair
will require and **how much time** each step will take, based on an expert
damage assessment (list of calculated positions + vehicle make).


## Quick Start

```bash
# 1. Create a virtual environment & install dependencies (Python 3.12)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. The model is pre-trained and you can use it, but you can run this step,
# don't forget to put the json file to ./data/
python -m model.train

# or with Comet
python -m model.train --comet

# 3. Start the prediction API
uvicorn service.app:app --reload
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`.


## Project Structure

```
pdr/
├── data/
│   └── orders_simplified_sample.json   # 491 labelled repair orders, not included in the repo, put it here to train
├── model/
│   ├── config.py          # Constants, hyperparameters, work-step definitions
│   ├── features.py        # Feature extraction pipeline (numeric + make + TF-IDF)
│   ├── model.py           # HurdleModel: per-step classifier + regressor
│   ├── train.py           # Training script with CV & CometML logging
│   └── predict.py         # Inference wrapper
├── service/
│   ├── schemas.py         # Pydantic request / response models
│   └── app.py             # FastAPI prediction service
├── snapshots/             # Saved artefacts (after training)
│   ├── hurdle_model.joblib
│   └── feature_pipeline.joblib
├── requirements.txt
└── README.md
```

## Approach

### Problem Formulation

Each repair order maps to 14 work-step categories.  For each category the
model must predict:

1. **Is the step required?** (binary)
2. **If yes, how much time will it take?** (positive continuous)

The output distribution has **excess zeros** – a typical order involves 3–7
of the 14 steps.  This makes it a natural fit for a **hurdle model**.

### Model Architecture: Hurdle Model

For every work step the system trains two stages:

| Stage | Task | Algorithm | Target |
|-------|------|-----------|--------|
| 1 — Gate | Binary classification | LightGBM Classifier | `time > 0` |
| 2 — Time | Regression (log-transformed) | LightGBM Regressor | `log(1 + time)` trained on positive samples only |

At inference the classifier decides whether the step is needed; if yes, the
regressor estimates the time.  Otherwise, the prediction is zero.

**Special cases:**
- The three painting steps (`paintingPreparation`, `paintingSpraying`,
  `paintingFinish`) are 0.87–0.97 correlated, so they share a single
  classifier to reduce model complexity.
- Steps with fewer than 25 positive training samples (`bodymeasurement`,
  `allTiresService`) fall back to the **median observed time** instead of a
  learned regressor.

### Feature Engineering

The raw input (variable-length list of calculated positions + car make) is
transformed into a fixed-width feature vector (~120 features):

| Feature Group | Count | Description |
|---------------|-------|-------------|
| Numeric aggregates | ~27 | Total price/time, per-department totals & counts, derived ratios |
| Car make (one-hot) | ~12 | Rare makes (< 10 orders) grouped into `OTHER` |
| TF-IDF on descriptions | ~80 | Unigrams + bigrams from German position texts |

### Evaluation (5-Fold Cross-Validation)

| Step                | F1 | MAE |
|---------------------|----|-----|
| calibration         | 0.608 ± 0.076 | 0.451 ± 0.109 |
| wheelmeasurement    | 0.628 ± 0.040 | 0.190 ± 0.030 |
| bodymeasurement     | 0.080 ± 0.160 | 0.057 ± 0.024 |
| dismounting         | 0.965 ± 0.006 | 0.940 ± 0.127 |
| bodyrepair          | 0.806 ± 0.035 | 1.159 ± 0.329 |
| assembly            | 0.968 ± 0.008 | 1.359 ± 0.144 |
| plasticrepair       | 0.701 ± 0.058 | 0.354 ± 0.081 |
| allTiresService     | 0.460 ± 0.408 | 0.087 ± 0.049 |
| cleaning            | 0.984 ± 0.005 | 0.416 ± 0.005 |
| paintingPreparation | 0.981 ± 0.004 | 1.540 ± 0.318 |
| paintingSpraying    | 0.982 ± 0.004 | 0.552 ± 0.108 |
| paintingFinish      | 0.971 ± 0.012 | 0.592 ± 0.093 |
| hailrepair (units!) | 0.991 ± 0.012 | 35.27 ± 9.84 |
| glas                | 0.535 ± 0.157 | 0.167 ± 0.066 |
| **Overall**         | **0.761 ± 0.046** | **3.081 ± 0.714** |

> **Note on hailrepair MAE:** The `hailrepair` step records values in a
> different scale (median ≈ 850 vs. < 7 for other steps, likely minutes vs.
> hours). Its relative error is ≈ 4%, which is comparable to other steps.

### API

```
POST /api/predict
```

Request body matches the `input` structure from the dataset:

```json
{
  "input": {
    "calculatedPositions": [
      {"text": "FAHRZEUGREINIGUNG", "totalPrice": 0, "totalTime": 0.6, "genericCostCenter": null}
    ],
    "make": "BMW"
  }
}
```

Response:

```json
{
  "predictions": [
    {"step": "cleaning", "predicted_hours": 1.37, "is_needed": true},
    {"step": "dismounting", "predicted_hours": 0.0, "is_needed": false}
  ],
  "total_predicted_hours": 1.37
}
```


## Reflection

### Biggest Weaknesses & Limitations

1. Small dataset (491 orders). With ≈ 100 features the model is at risk
   of overfitting.  The high CV variance for rare steps (`allTiresService`,
   `bodymeasurement`, `glas`) confirms this.
2. No spare-parts features. The task description mentions spare parts as
   a possible signal, but the provided data does not include them.
3. hailrepair scale mismatch. Values appear to be in minutes while
   all other steps are in hours. A production system should normalize units
   before training.
4. Text features are German-only and rely on surface-level TF-IDF.
   Domain-specific synonyms or misspellings are not handled.

### What I Would Do With More Time or Data

- More data: train a single multi-task neural network instead of
  14 × 2 independent models.  Shared lower layers could leverage cross-step
  correlations.
- Spare parts list: use as additional features (number of parts, categories, 
  total cost).
- Workshop-level features: if workshop ID is available, model
  workshop-specific speed profiles.
- Hyperparameter tuning: via Optuna with nested CV.
- Confidence intervals: via quantile regression or conformal prediction.

### Cold-Start Problem (New Workshop)

1. Start with a global model (trained on all workshops) as a baseline.
2. As the workshop records data, apply Bayesian updating: blend global
   priors with workshop-specific observations using a simple weighted average
   or a hierarchical model.
3. Flag predictions as "low confidence" when fewer than ~30 local orders
   exist, so schedulers know to add buffer time.

### Keeping Models Accurate Over Time

- Monitoring: track prediction residuals weekly.  Alert when mean error
  shifts by > 1 standard deviation (data drift).
- Feature drift: monitor input distributions (e.g., new car makes, new
  position texts) using Population Stability Index or KL-divergence.
- Retraining cadence: automated monthly retrain on a rolling window of
  the last 12 months. Promote new model only if CV metrics improve.
- Shadow mode: deploy new model alongside production; compare predictions
  before switching.

### Explainability for Non-Technical Users

- Show the **top 3 input features** that contributed most to each predicted
  step (via SHAP values), translated into plain language:
  *"Body repair predicted because the assessment includes 'SEITENTEIL
  ERSETZEN' with 5.2 estimated hours in the bodywork department."*
- Present predictions as a **Gantt-chart-style timeline** in the UI,
  so the workshop manager sees the schedule, not numbers.
- Provide a **confidence indicator** (green / yellow / red) based on how
  similar the current order is to historical orders the model was trained on.
