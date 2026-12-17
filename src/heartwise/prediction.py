from __future__ import annotations

import math
import os
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Protocol, TypeGuard

import numpy as np
import pandas as pd

from .data_cleaning import CATEGORICAL_VALUES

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

NUMERIC_FEATURES = (
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
)

CATEGORICAL_FEATURES = (
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
)


class ProbabilisticModel(Protocol):
    classes_: np.ndarray

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray: ...


def _is_probabilistic_model(model: object) -> TypeGuard[ProbabilisticModel]:
    return callable(getattr(model, "predict_proba", None)) and hasattr(
        model, "classes_"
    )


def _is_missing(value: object) -> bool:
    return value is None or value is pd.NA or (
        isinstance(value, (float, np.floating)) and math.isnan(float(value))
    )


def _prepare_prediction_input(features: Mapping[str, object]) -> pd.DataFrame:
    if not isinstance(features, Mapping):
        raise TypeError("Prediction input must be a mapping of feature names to values.")

    supplied_features = set(features)
    expected_features = set(PREDICTION_FEATURES)
    missing_features = expected_features - supplied_features
    unexpected_features = supplied_features - expected_features
    if missing_features or unexpected_features:
        details = []
        if missing_features:
            details.append(
                f"missing features: {sorted(missing_features, key=repr)}"
            )
        if unexpected_features:
            details.append(
                f"unexpected features: {sorted(unexpected_features, key=repr)}"
            )
        raise ValueError("Invalid prediction input (" + "; ".join(details) + ").")

    validated: dict[str, object] = {}
    for column in CATEGORICAL_FEATURES:
        value = features[column]
        if _is_missing(value):
            raise ValueError(f"{column} is required.")
        if not isinstance(value, str):
            raise TypeError(f"{column} must be a string.")
        if value not in CATEGORICAL_VALUES[column]:
            raise ValueError(f"Unexpected value for {column}: {value!r}.")
        validated[column] = value

    for column in NUMERIC_FEATURES:
        value = features[column]
        if _is_missing(value):
            if column == "Cholesterol":
                validated[column] = np.nan
                continue
            raise ValueError(f"{column} is required.")
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (Real, np.integer, np.floating)
        ):
            raise TypeError(f"{column} must be numeric.")

        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{column} must be finite.")
        if not numeric_value.is_integer():
            raise ValueError(f"{column} must contain a whole-number value.")
        if column in {"Age", "RestingBP", "MaxHR"} and numeric_value <= 0:
            raise ValueError(f"{column} must be greater than zero.")
        if column == "Cholesterol" and numeric_value < 0:
            raise ValueError("Cholesterol cannot be negative.")
        if column == "FastingBS" and numeric_value not in {0, 1}:
            raise ValueError("FastingBS must be 0 or 1.")

        validated[column] = (
            np.nan
            if column == "Cholesterol" and numeric_value == 0
            else int(numeric_value)
        )

    return pd.DataFrame(
        [{column: validated[column] for column in PREDICTION_FEATURES}],
        columns=PREDICTION_FEATURES,
    )


def load_registered_model(
    model_uri: str,
    tracking_uri: str | None = None,
) -> ProbabilisticModel:
    """Load a trusted registered model using the configured MLflow tracking store."""
    if not isinstance(model_uri, str) or not model_uri.strip():
        raise ValueError("model_uri must be a non-empty MLflow model URI.")

    if tracking_uri is not None:
        if not isinstance(tracking_uri, str):
            raise TypeError("tracking_uri must be a string.")
        if not tracking_uri.strip():
            raise ValueError("tracking_uri cannot be empty.")

    project_root = Path(__file__).resolve().parents[2]
    if tracking_uri is None:
        environment_tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
        if (
            environment_tracking_uri is not None
            and not environment_tracking_uri.strip()
        ):
            raise ValueError("MLFLOW_TRACKING_URI cannot be empty.")
        configured_tracking_uri = environment_tracking_uri or (
            f"sqlite:///{(project_root / 'mlflow.db').as_posix()}"
        )
    else:
        configured_tracking_uri = tracking_uri

    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(configured_tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)
    if not _is_probabilistic_model(model):
        raise TypeError(
            "The registered model must expose classes_ and predict_proba()."
        )
    return model


def predict_heart_disease_probability(
    model: ProbabilisticModel,
    features: Mapping[str, object],
) -> float:
    """Return the model probability for HeartDisease=1 for one complete input."""
    if not _is_probabilistic_model(model):
        raise TypeError("The model must expose classes_ and predict_proba().")

    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The model does not expose the HeartDisease=1 class.")

    probability_matrix = np.asarray(
        model.predict_proba(_prepare_prediction_input(features)),
        dtype=float,
    )
    if probability_matrix.shape != (1, len(classes)):
        raise ValueError("The model returned an invalid probability matrix shape.")

    probability = float(probability_matrix[0, classes.index(1)])
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("The model returned an invalid class probability.")
    return probability
