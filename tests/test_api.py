from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.heartwise.api import EDUCATIONAL_DISCLAIMER, create_app


class StubModel:
    classes_ = np.asarray([0, 1])

    def __init__(self) -> None:
        self.received_features = pd.DataFrame()

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.received_features = features.copy()
        return np.asarray([[0.2, 0.8]])


def valid_request() -> dict[str, object]:
    return {
        "Age": 60,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": 130,
        "Cholesterol": None,
        "FastingBS": 0,
        "RestingECG": "Normal",
        "MaxHR": 150,
        "ExerciseAngina": "N",
    }


def test_health_endpoint() -> None:
    with TestClient(create_app(model=StubModel())) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_homepage_serves_the_prediction_form() -> None:
    with TestClient(create_app(model=StubModel())) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "HeartWise" in response.text
    assert 'id="prediction-form"' in response.text
    assert 'class="workspace tab-panel"' in response.text
    assert 'class="score-ring score-ring-empty"' in response.text
    assert response.text.count('<details class="term-help">') == 4
    assert 'Penjelasan angina saat berolahraga' in response.text
    assert 'id="glossary-tab"' in response.text
    assert 'id="glossary-panel"' in response.text
    assert "HeartDisease = 1" in response.text
    assert "ECG / EKG" in response.text


def test_homepage_assets_are_served() -> None:
    with TestClient(create_app(model=StubModel())) as client:
        javascript = client.get("/static/app.js")
        stylesheet = client.get("/static/styles.css")

    assert javascript.status_code == 200
    assert 'fetch("/predict"' in javascript.text
    assert stylesheet.status_code == 200
    assert ".field-grid" in stylesheet.text


def test_prediction_endpoint_returns_probability_and_disclaimer() -> None:
    model = StubModel()
    with TestClient(create_app(model=model)) as client:
        response = client.post("/predict", json=valid_request())

    assert response.status_code == 200
    assert response.json() == {
        "heart_disease_probability": 0.8,
        "disclaimer": EDUCATIONAL_DISCLAIMER,
    }
    assert pd.isna(model.received_features.loc[0, "Cholesterol"])


def test_prediction_endpoint_allows_omitted_cholesterol() -> None:
    model = StubModel()
    payload = valid_request()
    payload.pop("Cholesterol")
    with TestClient(create_app(model=model)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert pd.isna(model.received_features.loc[0, "Cholesterol"])


def test_prediction_endpoint_rejects_out_of_domain_input() -> None:
    payload = valid_request()
    payload["FastingBS"] = 2
    with TestClient(create_app(model=StubModel())) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_prediction_endpoint_rejects_extra_features() -> None:
    payload = valid_request()
    payload["Oldpeak"] = 1.0
    with TestClient(create_app(model=StubModel())) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_prediction_endpoint_rejects_non_integer_values() -> None:
    payload = valid_request()
    payload["Age"] = 60.5
    with TestClient(create_app(model=StubModel())) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422
