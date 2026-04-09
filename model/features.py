"""Feature extraction pipeline.

Transforms raw JSON order data into a flat feature matrix suitable for
tree-based models.  The pipeline has three parts:

1. Numeric aggregates from calculatedPositions (totals, per-department).
2. Car make — one-hot encoded with rare makes grouped into OTHER.
3. TF-IDF over concatenated position descriptions (German text).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

from model.config import (
    GENERIC_DEPARTMENTS,
    MIN_MAKE_COUNT,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    WORKSTEPS,
)


def load_orders(path: str | Path) -> list[dict[str, Any]]:
    with open(path) as f:
        return json.load(f)


def build_targets(orders: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (Y_reg, Y_cls) DataFrames from order outputs."""
    y_reg = pd.DataFrame(
        [order["output"] for order in orders], columns=WORKSTEPS
    )
    y_cls = (y_reg > 0).astype(int)
    return y_reg, y_cls


# ---------------------------------------------------------------------------
# Numeric features
# ---------------------------------------------------------------------------

def _extract_numeric_row(positions: list[dict]) -> dict[str, float]:
    row: dict[str, float] = {
        "n_positions": len(positions),
        "total_price": 0.0,
        "total_time": 0.0,
        "n_nonzero_time": 0,
        "n_nonzero_price": 0,
    }

    dept_price: dict[str, float] = defaultdict(float)
    dept_time: dict[str, float] = defaultdict(float)
    dept_count: dict[str, int] = defaultdict(int)

    for p in positions:
        price = p.get("totalPrice", 0) or 0
        time_ = p.get("totalTime", 0) or 0
        row["total_price"] += price
        row["total_time"] += time_
        if time_ > 0:
            row["n_nonzero_time"] += 1
        if price > 0:
            row["n_nonzero_price"] += 1

        dept = p.get("genericCostCenter") or "none"
        dept_price[dept] += price
        dept_time[dept] += time_
        dept_count[dept] += 1

    all_depts = GENERIC_DEPARTMENTS + ["none"]
    for dept in all_depts:
        row[f"dept_{dept}_price"] = dept_price[dept]
        row[f"dept_{dept}_time"] = dept_time[dept]
        row[f"dept_{dept}_count"] = dept_count[dept]

    row["has_hail_dept"] = int(dept_count.get("hail", 0) > 0)
    row["avg_price_per_position"] = (
        row["total_price"] / max(row["n_positions"], 1)
    )
    row["avg_time_per_position"] = (
        row["total_time"] / max(row["n_positions"], 1)
    )

    return row


def extract_numeric_features(orders: list[dict]) -> pd.DataFrame:
    rows = [
        _extract_numeric_row(o["input"]["calculatedPositions"])
        for o in orders
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Make features
# ---------------------------------------------------------------------------

class MakeEncoder(BaseEstimator, TransformerMixin):
    """One-hot encodes car makes, grouping rare ones into OTHER."""

    def __init__(self, min_count: int = MIN_MAKE_COUNT):
        self.min_count = min_count
        self.known_makes_: list[str] = []

    def fit(self, makes: pd.Series, y=None):
        counts = makes.value_counts()
        self.known_makes_ = sorted(
            counts[counts >= self.min_count].index.tolist()
        )
        return self

    def transform(self, makes: pd.Series) -> pd.DataFrame:
        cleaned = makes.where(makes.isin(self.known_makes_), other="OTHER")
        dummies = pd.get_dummies(cleaned, prefix="make")
        for m in self.known_makes_ + ["OTHER"]:
            col = f"make_{m}"
            if col not in dummies.columns:
                dummies[col] = 0
        expected_cols = sorted(
            [f"make_{m}" for m in self.known_makes_] + ["make_OTHER"]
        )
        return dummies[expected_cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Text features
# ---------------------------------------------------------------------------

class PositionTextVectorizer(BaseEstimator, TransformerMixin):
    """TF-IDF over concatenated position description texts."""

    def __init__(
        self,
        max_features: int = TFIDF_MAX_FEATURES,
        ngram_range: tuple[int, int] = TFIDF_NGRAM_RANGE,
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.tfidf_: TfidfVectorizer | None = None

    def _texts(self, orders: list[dict]) -> list[str]:
        return [
            " ".join(
                p["text"]
                for p in o["input"]["calculatedPositions"]
                if p.get("text")
            )
            for o in orders
        ]

    def fit(self, orders: list[dict], y=None):
        self.tfidf_ = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
        )
        self.tfidf_.fit(self._texts(orders))
        return self

    def transform(self, orders: list[dict]) -> pd.DataFrame:
        assert self.tfidf_ is not None, "Call fit() first"
        matrix = self.tfidf_.transform(self._texts(orders))
        cols = [f"tfidf_{c}" for c in self.tfidf_.get_feature_names_out()]
        return pd.DataFrame(matrix.toarray(), columns=cols)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

class FeaturePipeline:
    """Combines numeric, make, and text features into a single DataFrame.

    Must be fit() on training data before transform() can be called.
    """

    def __init__(self):
        self.make_encoder = MakeEncoder()
        self.text_vectorizer = PositionTextVectorizer()
        self.feature_columns_: list[str] = []

    def fit(self, orders: list[dict]) -> "FeaturePipeline":
        makes = pd.Series([o["input"].get("make", "unknown") for o in orders])
        self.make_encoder.fit(makes)
        self.text_vectorizer.fit(orders)
        X = self._build(orders, makes)
        self.feature_columns_ = X.columns.tolist()
        return self

    def transform(self, orders: list[dict]) -> pd.DataFrame:
        makes = pd.Series([o["input"].get("make", "unknown") for o in orders])
        X = self._build(orders, makes)
        for col in self.feature_columns_:
            if col not in X.columns:
                X[col] = 0
        return X[self.feature_columns_]

    def fit_transform(self, orders: list[dict]) -> pd.DataFrame:
        self.fit(orders)
        return self.transform(orders)

    def _build(self, orders: list[dict], makes: pd.Series) -> pd.DataFrame:
        df_num = extract_numeric_features(orders)
        df_make = self.make_encoder.transform(makes)
        df_text = self.text_vectorizer.transform(orders)
        return pd.concat(
            [df_num.reset_index(drop=True),
             df_make.reset_index(drop=True),
             df_text.reset_index(drop=True)],
            axis=1,
        )
