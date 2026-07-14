from fastapi.testclient import TestClient

from api import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_returns_prediction_per_text():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"texts": ["I loved this movie", "This was terrible"]},
        )
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert len(predictions) == 2
    for prediction in predictions:
        assert prediction["label"] in ("positive", "negative")
        assert 0.0 <= prediction["score"] <= 1.0


def test_predict_rejects_empty_texts():
    with TestClient(app) as client:
        response = client.post("/predict", json={"texts": []})
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    with TestClient(app) as client:
        response = client.post("/predict", json={})
    assert response.status_code == 422
