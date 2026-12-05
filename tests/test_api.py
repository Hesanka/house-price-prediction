import os

import pytest
from fastapi.testclient import TestClient

GOOD = {
    "district": "colombo",
    "sub_location": "maharagama",
    "house_sqft": 1800,
    "land_perches": 10,
    "bedrooms": 3,
    "bathrooms": 2,
    "storeys": 2,
}


@pytest.fixture(scope="module")
def client(model_dir):
    os.environ["DISABLE_UI"] = "1"
    os.environ.pop("TELEMETRY_URL", None)
    os.environ.pop("PREDICT_API_KEY", None)
    import app.main as main
    from app.predictor import Predictor

    main.STATE["p"] = Predictor(model_dir)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["model_version"]


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    body = r.json()
    lo, hi = body["price_range_lkr"]
    assert lo < body["predicted_price_lkr"] < hi
    assert body["location_known"] is True
    assert len(body["top_factors"]) > 0


def test_unknown_sub_location_falls_back(client):
    r = client.post("/predict", json={**GOOD, "sub_location": "somewhere new"})
    assert r.status_code == 200 and r.json()["location_known"] is False


@pytest.mark.parametrize(
    "bad",
    [
        {"house_sqft": -5},
        {"district": "kandy"},
        {"bedrooms": 0},
        {"land_perches": 1000},
        {"unexpected": 1},
    ],
)
def test_contract_rejects_bad_input(client, bad):
    assert client.post("/predict", json={**GOOD, **bad}).status_code == 422


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setenv("PREDICT_API_KEY", "secret")
    assert client.post("/predict", json=GOOD).status_code == 401
    ok = client.post("/predict", json=GOOD, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200


def test_feedback_without_dashboard_is_accepted(client):
    rid = client.post("/predict", json=GOOD).json()["request_id"]
    r = client.post("/feedback", json={"request_id": rid, "actual_price_lkr": 3.5e7})
    assert r.status_code == 200
