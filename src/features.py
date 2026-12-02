"""Turn the loaded crash table into model inputs. Everything learned from data (which categories
are common, how many crashes each street has) is learned from the TRAINING rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CATEGORICAL = ["BOROUGH", "VEHICLE_1", "FACTOR_1", "FACTOR_2"]
NUMERIC = ["HOUR", "DAY_OF_WEEK", "MONTH", "IS_WEEKEND", "IS_LATE_NIGHT", "N_VEHICLES",
           "IS_BIKE_INVOLVED", "LATITUDE", "LONGITUDE", "STREET_RISK"]

# groups of features removed together in the ablation study
FEATURE_GROUPS = {
    "number of vehicles": ["N_VEHICLES"],
    "bike involved": ["IS_BIKE_INVOLVED"],
    "late night": ["IS_LATE_NIGHT"],
    "street risk score": ["STREET_RISK"],
    "coordinates": ["LATITUDE", "LONGITUDE"],
    "borough": ["BOROUGH"],
    "contributing factors": ["FACTOR_1", "FACTOR_2"],
    "vehicle type": ["VEHICLE_1"],
    "time of day / week / year": ["HOUR", "DAY_OF_WEEK", "MONTH", "IS_WEEKEND", "IS_LATE_NIGHT"],
}


class CrashFeatures(BaseEstimator, TransformerMixin):
    """Keeps the most common categories (others -> "other") and adds STREET_RISK, the number of
    training crashes on the same street in the same borough (as in the original project, but
    without counting test rows)."""

    def __init__(self, top_k: int = 25, drop: tuple[str, ...] = ()):
        self.top_k = top_k
        self.drop = drop

    def fit(self, X: pd.DataFrame, y=None):
        self.categories_ = {}
        for col in CATEGORICAL:
            top = X[col].value_counts().index[: self.top_k].tolist()
            self.categories_[col] = sorted(set(top) | {"other"})
        self.street_counts_ = X["STREET_KEY"].value_counts()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for col in NUMERIC:
            if col == "STREET_RISK":
                out[col] = X["STREET_KEY"].map(self.street_counts_).fillna(0).astype(float)
            else:
                out[col] = X[col].astype(float)
        for col in CATEGORICAL:
            values = X[col].where(X[col].isin(self.categories_[col]), "other")
            out[col] = pd.Categorical(values, categories=self.categories_[col])
        return out.drop(columns=[c for c in self.drop if c in out.columns])

    @property
    def feature_names(self) -> list[str]:
        return [c for c in NUMERIC + CATEGORICAL if c not in self.drop]


def one_hot(X: pd.DataFrame) -> pd.DataFrame:
    """For models without native categorical support. Categories are fixed by CrashFeatures, so
    training and test data always get the same columns. Missing coordinates become -1 plus a flag."""
    X = X.copy()
    if "LATITUDE" in X:
        X["COORDS_MISSING"] = X["LATITUDE"].isna().astype(float)
        X[["LATITUDE", "LONGITUDE"]] = X[["LATITUDE", "LONGITUDE"]].fillna(-1)
    return pd.get_dummies(X, columns=[c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)],
                          dtype=float)