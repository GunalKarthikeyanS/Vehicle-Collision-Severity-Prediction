"""Serving: turn one crash report into model input, and load the saved model to score it.

The report is first written as a one-row table with the same columns as the NYC CSV, then
passed through src.data.prepare() and CrashFeatures, exactly like the training data."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.data import FACTOR_COLS, INJURY_COLS, USE_COLS, VEHICLE_COLS, prepare
from src.features import CrashFeatures


def report_to_raw(crash_datetime: datetime, borough: str | None = None,
                  latitude: float | None = None, longitude: float | None = None,
                  on_street_name: str | None = None, vehicle_types: list[str] | None = None,
                  contributing_factor_1: str | None = None,
                  contributing_factor_2: str | None = None) -> pd.DataFrame:
    """One crash report -> one row in the CSV's format (missing values stay missing)."""
    row = {col: None for col in USE_COLS}
    row["CRASH DATE"] = crash_datetime.strftime("%m/%d/%Y")
    row["CRASH TIME"] = crash_datetime.strftime("%H:%M")
    row["BOROUGH"] = borough
    row["LATITUDE"] = None if latitude is None else str(latitude)
    row["LONGITUDE"] = None if longitude is None else str(longitude)
    row["ON STREET NAME"] = on_street_name
    for col in INJURY_COLS:                       # the target is not known when a crash is reported
        row[col] = "0"
    for col, value in zip(FACTOR_COLS, [contributing_factor_1, contributing_factor_2]):
        row[col] = value
    for col, value in zip(VEHICLE_COLS, (vehicle_types or [])[:5]):
        row[col] = value
    return pd.DataFrame([row], columns=USE_COLS).astype(object)


def save_features(feats: CrashFeatures, path: Path) -> None:
    """Save what CrashFeatures learned from the training data as plain JSON (no pickle)."""
    path.write_text(json.dumps({
        "top_k": feats.top_k,
        "categories": feats.categories_,
        "street_counts": {k: int(v) for k, v in feats.street_counts_.items()},
    }), encoding="utf-8")


def load_features(path: Path) -> CrashFeatures:
    saved = json.loads(path.read_text(encoding="utf-8"))
    feats = CrashFeatures(top_k=saved["top_k"])
    feats.categories_ = saved["categories"]
    feats.street_counts_ = pd.Series(saved["street_counts"], dtype=float)
    return feats


class CollisionModel:
    """The trained LightGBM model plus its feature preparation, loaded from a model folder."""

    def __init__(self, model_dir: str | Path = "model"):
        import lightgbm as lgb                    # imported here so the rest works without it
        model_dir = Path(model_dir)
        self.booster = lgb.Booster(model_file=str(model_dir / "lightgbm.txt"))
        self.features = load_features(model_dir / "features.json")
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))

    def predict(self, **report) -> float:
        row = prepare(report_to_raw(**report))
        if row.empty:
            raise ValueError("The crash report has no valid date and time.")
        X = self.features.transform(row)
        return float(self.booster.predict(X)[0])