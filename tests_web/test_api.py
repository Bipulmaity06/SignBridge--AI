"""API tests for the FastAPI web backend (web_api/server.py)."""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from web_api.server import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    """Shared FastAPI TestClient so the trained model loads once per test session."""
    with TestClient(app) as test_client:
        yield test_client


def _make_sample_hand(offset_x: float = 0.4, offset_y: float = 0.6):
    """Build a synthetic 21-point MediaPipe hand landmark list."""
    return [
        {"x": offset_x + i * 0.01, "y": offset_y - i * 0.015, "z": -i * 0.002}
        for i in range(21)
    ]


def test_health_endpoint(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["num_classes"] == 36
    assert "0" in body["labels"] and "Z" in body["labels"]


def test_predict_single_hand_returns_label_confidence_top3(client: TestClient):
    payload = {"hands": [_make_sample_hand()]}
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert isinstance(body["label"], str)
    assert 0.0 <= body["confidence"] <= 1.0
    assert len(body["top3"]) == 3
    assert body["top3"][0]["label"] == body["label"]


def test_predict_empty_hands_returns_null_label(client: TestClient):
    res = client.post("/predict", json={"hands": []})
    assert res.status_code == 200
    body = res.json()
    assert body["label"] is None
    assert body["confidence"] == 0.0
    assert body["top3"] == []


def test_predict_invalid_landmark_count_returns_422(client: TestClient):
    bad_payload = {"hands": [_make_sample_hand()[:10]]}
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422
