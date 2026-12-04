"""The API must prepare a crash report exactly like training prepares the same crash from the CSV."""
from datetime import datetime

import pandas as pd

from src.data import load, prepare
from src.features import CrashFeatures
from src.inference import load_features, report_to_raw, save_features

CSV = """CRASH DATE,CRASH TIME,BOROUGH,LATITUDE,LONGITUDE,ON STREET NAME,NUMBER OF PERSONS INJURED,NUMBER OF PERSONS KILLED,NUMBER OF PEDESTRIANS INJURED,NUMBER OF PEDESTRIANS KILLED,NUMBER OF CYCLIST INJURED,NUMBER OF CYCLIST KILLED,NUMBER OF MOTORIST INJURED,NUMBER OF MOTORIST KILLED,CONTRIBUTING FACTOR VEHICLE 1,CONTRIBUTING FACTOR VEHICLE 2,VEHICLE TYPE CODE 1,VEHICLE TYPE CODE 2,VEHICLE TYPE CODE 3,VEHICLE TYPE CODE 4,VEHICLE TYPE CODE 5
11/20/2026,23:30,BROOKLYN,40.6782,-73.9442,ATLANTIC AVENUE,1,0,0,0,1,0,0,0,Driver Inattention/Distraction,Unspecified,Sedan,E-Bike,,,
03/02/2025,07:05,,,,BELT PARKWAY,0,0,0,0,0,0,0,0,Following Too Closely,,Station Wagon/Sport Utility Vehicle,Sedan,Box Truck,,
"""

REPORTS = [
    dict(crash_datetime=datetime(2026, 11, 20, 23, 30), borough="BROOKLYN", latitude=40.6782,
         longitude=-73.9442, on_street_name="ATLANTIC AVENUE", vehicle_types=["Sedan", "E-Bike"],
         contributing_factor_1="Driver Inattention/Distraction", contributing_factor_2="Unspecified"),
    dict(crash_datetime=datetime(2025, 3, 2, 7, 5), on_street_name="BELT PARKWAY",
         vehicle_types=["Station Wagon/Sport Utility Vehicle", "Sedan", "Box Truck"],
         contributing_factor_1="Following Too Closely"),
]


def test_report_is_prepared_like_the_csv(tmp_path):
    path = tmp_path / "crashes.csv"
    path.write_text(CSV)
    from_csv = load(str(path)).drop(columns="SERIOUS_CRASH")
    from_api = pd.concat([prepare(report_to_raw(**r)) for r in REPORTS], ignore_index=True)
    from_api = from_api.drop(columns="SERIOUS_CRASH")
    pd.testing.assert_frame_equal(from_csv, from_api, check_dtype=False)


def test_saved_features_give_the_same_model_input(tmp_path):
    path = tmp_path / "crashes.csv"
    path.write_text(CSV)
    data = load(str(path))
    feats = CrashFeatures(top_k=1).fit(data)
    save_features(feats, tmp_path / "features.json")
    loaded = load_features(tmp_path / "features.json")
    pd.testing.assert_frame_equal(feats.transform(data), loaded.transform(data))