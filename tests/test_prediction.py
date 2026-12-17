from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.heartwise.prediction import (
    PREDICTION_FEATURES,
    load_registered_model,
    predict_heart_disease_probability,
)


class StubModel:
    def __init__(
        self,
        classes: tuple[int, ...] = (0, 1),
        probabilities: tuple[float, ...] = (0.25, 0.75),
    ) -> None:
        self.classes_ = np.asarray(classes)
        self.probabilities = probabilities
        self.received_features = pd.DataFrame()

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        self.received_features = features.copy()
        return np.asarray([self.probabilities])


@pytest.fixture
def valid_features() -> dict[str, object]:
    return {
        "Age": 60,
        "Sex": "M",
        "ChestPainType": "ASY",
        "RestingBP": 130,
        "Cholesterol": 0,
        "FastingBS": 0,
        "RestingECG": "Normal",
        "MaxHR": 150,
        "ExerciseAngina": "N",
    }


def test_prediction_uses_ordered_features_and_positive_class_probability(
    valid_features: dict[str, object],
) -> None:
    model = StubModel(classes=(1, 0), probabilities=(0.8, 0.2))

    probability = predict_heart_disease_probability(model, valid_features)

    assert probability == 0.8
    assert tuple(model.received_features.columns) == PREDICTION_FEATURES
    assert pd.isna(model.received_features.loc[0, "Cholesterol"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"Age": 0}, "Age must be greater than zero"),
        ({"RestingBP": 0}, "RestingBP must be greater than zero"),
        ({"Cholesterol": -1}, "Cholesterol cannot be negative"),
        ({"FastingBS": 2}, "FastingBS must be 0 or 1"),
        ({"MaxHR": 150.5}, "MaxHR must contain a whole-number value"),
        ({"Sex": "X"}, "Unexpected value for Sex"),
        ({"ChestPainType": None}, "ChestPainType is required"),
        ({"Age": np.inf}, "Age must be finite"),
    ],
)
def test_invalid_prediction_values_are_rejected(
    valid_features: dict[str, object],
    change: dict[str, object],
    message: str,
) -> None:
    valid_features.update(change)

    with pytest.raises((TypeError, ValueError), match=message):
        predict_heart_disease_probability(StubModel(), valid_features)


def test_missing_or_unexpected_feature_names_are_rejected(
    valid_features: dict[str, object],
) -> None:
    valid_features.pop("Sex")
    valid_features["Oldpeak"] = 1.0

    with pytest.raises(ValueError, match="missing features.*Sex"):
        predict_heart_disease_probability(StubModel(), valid_features)


def test_cholesterol_can_be_unknown(
    valid_features: dict[str, object],
) -> None:
    model = StubModel()
    valid_features["Cholesterol"] = None

    predict_heart_disease_probability(model, valid_features)

    assert pd.isna(model.received_features.loc[0, "Cholesterol"])


def test_model_without_predict_proba_is_rejected(
    valid_features: dict[str, object],
) -> None:
    with pytest.raises(TypeError, match="predict_proba"):
        predict_heart_disease_probability(object(), valid_features)


def test_load_registered_model_uses_project_tracking_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlflow
    import mlflow.sklearn

    model = StubModel()
    loaded_uris: list[str] = []
    tracking_uris: list[str] = []
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setattr(mlflow, "set_tracking_uri", tracking_uris.append)
    monkeypatch.setattr(
        mlflow.sklearn,
        "load_model",
        lambda model_uri: loaded_uris.append(model_uri) or model,
    )

    loaded_model = load_registered_model("models:/HeartWiseRiskModel/1")

    assert loaded_model is model
    assert loaded_uris == ["models:/HeartWiseRiskModel/1"]
    assert tracking_uris[0].endswith("/mlflow.db")
