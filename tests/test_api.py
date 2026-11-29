
import pytest
from fastapi.testclient import TestClient
from mp297.api import app

client = TestClient(app)


# Test 1: Check whether API health endpoint works
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


# Test 2: Check prediction with valid input
def test_valid_prediction():
    payload = {
        "storage_days": 10,
        "temp_set_c": 5,
        "humidity_pct": 70,
        "power_cuts_hours": 2,
        "bag_weight_kg": 50,
        "door_openings_per_day": 3,
        "crop": "Potato",
        "chamber": "A"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200

    result = response.json()
    assert "predicted_spoilage_pct" in result
    assert result["crop"] == "Potato"
    assert result["chamber"] == "A"


# Test 3: Reject negative temperature
def test_negative_temperature():
    payload = {
        "storage_days": 10,
        "temp_set_c": -5,
        "humidity_pct": 70,
        "power_cuts_hours": 2,
        "bag_weight_kg": 50,
        "door_openings_per_day": 3,
        "crop": "Potato",
        "chamber": "A"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


# Test 4: Reject bag weight above 80 kg
def test_excessive_bag_weight():
    payload = {
        "storage_days": 10,
        "temp_set_c": 5,
        "humidity_pct": 70,
        "power_cuts_hours": 2,
        "bag_weight_kg": 100,
        "door_openings_per_day": 3,
        "crop": "Potato",
        "chamber": "A"
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
