import pytest

from bd_crime.data import load_raw
from bd_crime.schema import CLASSES, FEATURES


@pytest.fixture(scope="module")
def client():
    from app import app
    return app.test_client()


@pytest.fixture(scope="module")
def row():
    r = load_raw().iloc[0][FEATURES].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}


def test_home(client):
    assert client.get("/").status_code == 200


def test_health(client):
    j = client.get("/api/health").get_json()
    assert j["status"] == "ok" and j["classes"] == CLASSES


def test_api_predict_one(client, row):
    j = client.post("/api/predict", json=row).get_json()
    assert j["prediction"] in CLASSES


def test_api_predict_rows(client, row):
    j = client.post("/api/predict", json={"rows": [row, row]}).get_json()
    assert len(j["predictions"]) == 2


def test_api_bad_input(client):
    assert client.post("/api/predict", json={"incident_place": "narnia"}).status_code == 400
    assert client.post("/api/predict", data="not json").status_code == 400


def test_form_predict(client, row):
    r = client.post("/predict", data={k: str(v) for k, v in row.items()})
    assert r.status_code == 200 and b"Predicted crime type" in r.data
