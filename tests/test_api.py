"""API tests with the real saved model (skipped if model/ hasn't been exported yet)."""
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
MODEL = Path(__file__).resolve().parents[1] / "model"
pytestmark = pytest.mark.skipif(not (MODEL / "lightgbm.txt").exists(),
                                reason="run `python export_model.py` first")

from fastapi.testclient import TestClient   # noqa: E402

import api                                   # noqa: E402

REPORT = {"crash_datetime": "2026-11-20T23:30:00", "borough": "BROOKLYN",
          "latitude": 40.6782, "longitude": -73.9442, "on_street_name": "ATLANTIC AVENUE",
          "vehicle_types": ["Sedan", "E-Bike"],
          "contributing_factor_1": "Driver Inattention/Distraction"}


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as c:          # runs the startup step that loads the model
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_returns_a_probability_and_consistent_flags(client):
    r = client.post("/predict", json=REPORT).json()
    assert 0 <= r["probability_serious"] <= 1
    t = r["thresholds"]
    assert r["high_recall_flag"] == (r["probability_serious"] >= t["high_recall"])
    assert r["balanced_flag"] == (r["probability_serious"] >= t["balanced"])


def test_minimal_report_works(client):
    r = client.post("/predict", json={"crash_datetime": "2025-03-02T07:05:00"})
    assert r.status_code == 200


def test_invalid_reports_are_rejected(client):
    assert client.post("/predict", json={"borough": "BROOKLYN"}).status_code == 422   # no time
    too_many = dict(REPORT, vehicle_types=["Sedan"] * 6)
    assert client.post("/predict", json=too_many).status_code == 422