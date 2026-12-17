from __future__ import annotations

import math
import os
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data_cleaning import CATEGORICAL_VALUES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_URI = "models:/HeartWiseRiskModel/1"

# Oldpeak and ST_Slope are excluded: they require exercise stress-test results.
PREDICTION_FEATURES = (
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
)

_POSITIVE_INTEGER_FEATURES = ("Age", "RestingBP", "MaxHR")
_CATEGORICAL_FEATURES = tuple(
    column for column in PREDICTION_FEATURES if column in CATEGORICAL_VALUES
)


def default_tracking_uri() -> str:
    """Return MLFLOW_TRACKING_URI if set, otherwise the project-root mlflow.db."""
    configured = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if configured:
        return configured
    return f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"


def load_registered_model(model_uri: str = DEFAULT_MODEL_URI) -> Any:
    """Load a registered scikit-learn model and check it can score HeartWise inputs.

    Loading an MLflow model can execute code stored in the artifact, so only load
    models you trust (see MLFLOW_ALLOW_MODEL_CODE_EXECUTION in the README).
    """
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(default_tracking_uri())
    model = mlflow.sklearn.load_model(model_uri)
    _validate_model(model)
    return model


def _validate_model(model: Any) -> None:
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("The loaded model does not provide predict_proba().")
    classes = getattr(model, "classes_", None)
    if classes is None or 1 not in list(classes):
        raise ValueError("The loaded model was not trained with a HeartDisease=1 class.")
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None and tuple(feature_names) != PREDICTION_FEATURES:
        raise ValueError(
            "The loaded model expects different input features: "
            f"{list(feature_names)}."
        )


def _require_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def _require_whole_number(name: str, value: object) -> int:
    number = _require_number(name, value)
    if not number.is_integer():
        raise ValueError(f"{name} must be a whole number.")
    return int(number)


def prepare_prediction_input(features: Mapping[str, object]) -> pd.DataFrame:
    """Validate one set of the nine features and return it as a one-row frame."""
    if not isinstance(features, Mapping):
        raise TypeError("Prediction input must be a mapping of feature names to values.")

    missing = [name for name in PREDICTION_FEATURES if name not in features]
    unexpected = sorted(str(name) for name in features if name not in PREDICTION_FEATURES)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing features: {missing}")
        if unexpected:
            details.append(f"unexpected features: {unexpected}")
        raise ValueError("Invalid prediction input (" + "; ".join(details) + ").")

    row: dict[str, object] = {}
    for name in _POSITIVE_INTEGER_FEATURES:
        number = _require_whole_number(name, features[name])
        if number <= 0:
            raise ValueError(f"{name} must be greater than zero.")
        row[name] = number

    fasting_bs = _require_whole_number("FastingBS", features["FastingBS"])
    if fasting_bs not in (0, 1):
        raise ValueError("FastingBS must be 0 or 1.")
    row["FastingBS"] = fasting_bs

    # Zero is the dataset's "not recorded" sentinel, so it is scored as missing.
    cholesterol = features["Cholesterol"]
    if cholesterol is None:
        row["Cholesterol"] = np.nan
    else:
        number = _require_number("Cholesterol", cholesterol)
        if number < 0:
            raise ValueError("Cholesterol cannot be negative.")
        row["Cholesterol"] = np.nan if number == 0 else number

    for name in _CATEGORICAL_FEATURES:
        value = features[name]
        if value not in CATEGORICAL_VALUES[name]:
            raise ValueError(
                f"{name} must be one of {sorted(CATEGORICAL_VALUES[name])}."
            )
        row[name] = value

    frame = pd.DataFrame([row], columns=list(PREDICTION_FEATURES))
    frame["Cholesterol"] = frame["Cholesterol"].astype(float)
    return frame


def predict_heart_disease_probability(
    model: Any, features: Mapping[str, object]
) -> float:
    """Return the model's estimated probability for HeartDisease=1.

    This is an educational estimate, not a diagnosis or clinical risk assessment.
    """
    frame = prepare_prediction_input(features)
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The model was not trained with a HeartDisease=1 class.")
    probabilities = np.asarray(model.predict_proba(frame), dtype=float)
    probability = float(probabilities[0, classes.index(1)])
    if not 0.0 <= probability <= 1.0:
        raise ValueError("The model returned a probability outside the 0-1 range.")
    return probability
