import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.heartwise import api


class FixedModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.array([[0.3, 0.7]])


VALID_PAYLOAD = {
    "Age": 60,
    "Sex": "M",
    "ChestPainType": "ASY",
    "RestingBP": 130,
    "Cholesterol": 240,
    "FastingBS": 0,
    "RestingECG": "Normal",
    "MaxHR": 150,
    "ExerciseAngina": "N",
}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(api, "load_registered_model", lambda uri: FixedModel())
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_probability_and_disclaimer(client: TestClient) -> None:
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    body = response.json()
    assert body["heart_disease_probability"] == pytest.approx(0.7)
    assert "not a diagnosis" in body["disclaimer"]


@pytest.mark.parametrize("cholesterol", ["omitted", None, 0])
def test_cholesterol_may_be_omitted_null_or_zero(
    client: TestClient, cholesterol: object
) -> None:
    payload = dict(VALID_PAYLOAD)
    if cholesterol == "omitted":
        del payload["Cholesterol"]
    else:
        payload["Cholesterol"] = cholesterol

    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("Age", 0),
        ("Age", 500),
        ("Age", "60"),
        ("Sex", "X"),
        ("FastingBS", 2),
        ("Cholesterol", -5),
        ("MaxHR", 12.5),
    ],
)
def test_invalid_values_are_rejected(
    client: TestClient, name: str, value: object
) -> None:
    payload = dict(VALID_PAYLOAD, **{name: value})

    assert client.post("/predict", json=payload).status_code == 422


def test_missing_and_unexpected_fields_are_rejected(client: TestClient) -> None:
    missing = {key: value for key, value in VALID_PAYLOAD.items() if key != "MaxHR"}
    unexpected = dict(VALID_PAYLOAD, Oldpeak=1.0)

    assert client.post("/predict", json=missing).status_code == 422
    assert client.post("/predict", json=unexpected).status_code == 422


def test_browser_page_and_assets_are_served(client: TestClient) -> None:
    page = client.get("/")

    assert page.status_code == 200
    assert "HeartWise" in page.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_predict_returns_503_when_model_cannot_be_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(uri: str):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(api, "load_registered_model", fail)
    with TestClient(api.app) as test_client:
        assert test_client.get("/health").json()["model_loaded"] is False
        assert test_client.post("/predict", json=VALID_PAYLOAD).status_code == 503
