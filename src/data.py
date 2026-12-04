"""Load the NYC crash data and build the target and the features known when a crash is reported."""
from __future__ import annotations

import numpy as np
import pandas as pd

INJURY_COLS = [
    "NUMBER OF PERSONS INJURED", "NUMBER OF PERSONS KILLED",
    "NUMBER OF PEDESTRIANS INJURED", "NUMBER OF PEDESTRIANS KILLED",
    "NUMBER OF CYCLIST INJURED", "NUMBER OF CYCLIST KILLED",
    "NUMBER OF MOTORIST INJURED", "NUMBER OF MOTORIST KILLED",
]
VEHICLE_COLS = [f"VEHICLE TYPE CODE {i}" for i in range(1, 6)]
FACTOR_COLS = ["CONTRIBUTING FACTOR VEHICLE 1", "CONTRIBUTING FACTOR VEHICLE 2"]
USE_COLS = (["CRASH DATE", "CRASH TIME", "BOROUGH", "LATITUDE", "LONGITUDE", "ON STREET NAME"]
            + INJURY_COLS + FACTOR_COLS + VEHICLE_COLS)

# Bicycles and e-bikes appear under many spellings ("Bike", "E-Bike", "BICYCLE", "Bicyclist"...);
# motorised "Motorbike", "Minibike" and "Dirt Bike" are not bicycles
BIKE_PATTERN = r"(?<!motor)(?<!mini)(?<!dirt )bike|bicyc"
# rough bounding box of New York City; coordinates outside it (often 0, 0) are errors
NYC_LAT, NYC_LON = (40.45, 40.95), (-74.30, -73.65)


def load(path: str) -> pd.DataFrame:
    """Read the CSV and return one row per crash with the target and raw features."""
    df = pd.read_csv(path, usecols=USE_COLS, dtype=str, low_memory=False)
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Build the target and features from raw rows (all columns as strings, named as in the CSV).
    Used for the CSV in training and for single crash reports in the API, so both get exactly
    the same processing."""
    # ---- target: anyone injured or killed ----

    # ---- target: anyone injured or killed ----
    counts = df[INJURY_COLS].apply(pd.to_numeric, errors="coerce").fillna(0)
    out = pd.DataFrame({"SERIOUS_CRASH": (counts > 0).any(axis=1).astype(int)})

    # ---- time (only used features, plus YEAR for the time-based split) ----
    date = pd.to_datetime(df["CRASH DATE"], format="%m/%d/%Y", errors="coerce")
    time = pd.to_datetime(df["CRASH TIME"], format="%H:%M", errors="coerce")
    out["YEAR"] = date.dt.year
    out["MONTH"] = date.dt.month
    out["DAY_OF_WEEK"] = date.dt.day_of_week
    out["HOUR"] = time.dt.hour
    out["IS_WEEKEND"] = out["DAY_OF_WEEK"].isin([5, 6]).astype(int)
    out["IS_LATE_NIGHT"] = out["HOUR"].between(0, 5).astype(int)   # 12 AM to 5 AM

    # ---- location: missing borough is kept as its own category (mostly highways) ----
    out["BOROUGH"] = df["BOROUGH"].fillna("UNKNOWN").str.strip().str.upper()
    lat = pd.to_numeric(df["LATITUDE"], errors="coerce")
    lon = pd.to_numeric(df["LONGITUDE"], errors="coerce")
    ok = lat.between(*NYC_LAT) & lon.between(*NYC_LON)
    out["LATITUDE"] = lat.where(ok)
    out["LONGITUDE"] = lon.where(ok)
    street = df["ON STREET NAME"].fillna("").str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
    out["STREET_KEY"] = out["BOROUGH"] + "_" + street       # used for the street risk score

    # ---- vehicles and causes: "Unspecified" stays a category instead of deleting the row ----
    vehicles = df[VEHICLE_COLS].apply(lambda s: s.str.strip().str.lower())
    out["N_VEHICLES"] = vehicles.notna().sum(axis=1)
    out["IS_BIKE_INVOLVED"] = vehicles.apply(
        lambda s: s.str.contains(BIKE_PATTERN, na=False)).any(axis=1).astype(int)
    out["VEHICLE_1"] = vehicles["VEHICLE TYPE CODE 1"].fillna("missing")
    for i, col in enumerate(FACTOR_COLS, start=1):
        out[f"FACTOR_{i}"] = df[col].fillna("missing").str.strip().str.lower()

    out = out.dropna(subset=["YEAR", "HOUR"]).reset_index(drop=True)
    out["YEAR"] = out["YEAR"].astype(int)
    for col in ["MONTH", "DAY_OF_WEEK", "HOUR"]:
        out[col] = out[col].astype(int)
    return out