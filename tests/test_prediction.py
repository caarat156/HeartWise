import math

import numpy as np
import pandas as pd
import pytest

from src.heartwise.prediction import (
    PREDICTION_FEATURES,
    predict_heart_disease_probability,
    prepare_prediction_input,
)


class RecordingModel:
    """Minimal stand-in for the fitted pipeline that records what it is given."""

    def __init__(self, classes=(0, 1), probability=0.25) -> None:
        self.classes_ = np.array(classes)
        self.probability = probability
        self.received: pd.DataFrame | None = None

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self.received = frame
        row = [0.0] * len(self.classes_)
        positive = list(self.classes_).index(1)
        row[positive] = self.probability
        row[1 - positive] = 1 - self.probability
        return np.array([row])


@pytest.fixture
def features() -> dict[str, object]:
    return {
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


def test_prediction_uses_nine_features_without_stress_test_inputs() -> None:
    assert len(PREDICTION_FEATURES) == 9
    assert "Oldpeak" not in PREDICTION_FEATURES
    assert "ST_Slope" not in PREDICTION_FEATURES


def test_probability_for_positive_class_is_returned(features: dict[str, object]) -> None:
    model = RecordingModel(probability=0.25)

    probability = predict_heart_disease_probability(model, features)

    assert probability == pytest.approx(0.25)
    assert model.received is not None
    assert list(model.received.columns) == list(PREDICTION_FEATURES)
    assert len(model.received) == 1


def test_positive_class_is_located_by_label_not_position(
    features: dict[str, object],
) -> None:
    model = RecordingModel(classes=(1, 0), probability=0.8)

    assert predict_heart_disease_probability(model, features) == pytest.approx(0.8)


@pytest.mark.parametrize("cholesterol", [None, 0])
def test_unknown_or_zero_cholesterol_is_scored_as_missing(
    features: dict[str, object], cholesterol: object
) -> None:
    features["Cholesterol"] = cholesterol

    frame = prepare_prediction_input(features)

    assert math.isnan(frame.loc[0, "Cholesterol"])


def test_input_mapping_is_not_modified(features: dict[str, object]) -> None:
    features["Cholesterol"] = 0
    original = dict(features)

    prepare_prediction_input(features)

    assert features == original


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("Age", 0, "Age must be greater than zero"),
        ("Age", 40.5, "Age must be a whole number"),
        ("Age", "60", "Age must be a number"),
        ("Age", True, "Age must be a number"),
        ("RestingBP", -10, "RestingBP must be greater than zero"),
        ("MaxHR", float("inf"), "MaxHR must be a finite number"),
        ("MaxHR", None, "MaxHR must be a number"),
        ("FastingBS", 2, "FastingBS must be 0 or 1"),
        ("Cholesterol", -1, "Cholesterol cannot be negative"),
        ("Cholesterol", float("nan"), "Cholesterol must be a finite number"),
        ("Sex", "X", "Sex must be one of"),
        ("ChestPainType", None, "ChestPainType must be one of"),
        ("ExerciseAngina", "y", "ExerciseAngina must be one of"),
    ],
)
def test_invalid_values_are_rejected(
    features: dict[str, object], name: str, value: object, message: str
) -> None:
    features[name] = value

    with pytest.raises((TypeError, ValueError), match=message):
        predict_heart_disease_probability(RecordingModel(), features)


def test_missing_feature_is_rejected(features: dict[str, object]) -> None:
    del features["MaxHR"]

    with pytest.raises(ValueError, match="missing features"):
        predict_heart_disease_probability(RecordingModel(), features)


def test_unexpected_feature_is_rejected(features: dict[str, object]) -> None:
    features["Oldpeak"] = 1.0

    with pytest.raises(ValueError, match="unexpected features"):
        predict_heart_disease_probability(RecordingModel(), features)


def test_model_without_positive_class_is_rejected(features: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="HeartDisease=1"):
        predict_heart_disease_probability(RecordingModel(classes=(0, 2)), features)
