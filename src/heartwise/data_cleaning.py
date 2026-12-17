from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

EXPECTED_COLUMNS = (
    "Age",
    "Sex",
    "ChestPainType",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "RestingECG",
    "MaxHR",
    "ExerciseAngina",
    "Oldpeak",
    "ST_Slope",
    "HeartDisease",
)

CATEGORICAL_VALUES = {
    "Sex": {"F", "M"},
    "ChestPainType": {"ASY", "ATA", "NAP", "TA"},
    "RestingECG": {"LVH", "Normal", "ST"},
    "ExerciseAngina": {"N", "Y"},
    "ST_Slope": {"Down", "Flat", "Up"},
}

NUMERIC_COLUMNS = (
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "Oldpeak",
    "HeartDisease",
)
INTEGER_COLUMNS = (
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "HeartDisease",
)
FEATURE_COLUMNS = tuple(column for column in EXPECTED_COLUMNS if column != "HeartDisease")


def validate_heart_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate schema, domains, and numeric types without changing values."""
    if data.empty:
        raise ValueError("The heart-disease dataset is empty.")
    if data.columns.duplicated().any():
        raise ValueError("The dataset contains duplicate column names.")

    actual_columns = set(data.columns)
    expected_columns = set(EXPECTED_COLUMNS)
    missing_columns = expected_columns - actual_columns
    unexpected_columns = actual_columns - expected_columns
    if missing_columns or unexpected_columns:
        details = []
        if missing_columns:
            details.append(f"missing columns: {sorted(missing_columns, key=repr)}")
        if unexpected_columns:
            details.append(
                f"unexpected columns: {sorted(unexpected_columns, key=repr)}"
            )
        raise ValueError("Unexpected dataset schema (" + "; ".join(details) + ").")

    validated = data.loc[:, EXPECTED_COLUMNS].copy()
    if validated.duplicated().any():
        raise ValueError(
            "The dataset contains exact duplicate rows; review them before training."
        )
    if validated["HeartDisease"].isna().any():
        raise ValueError("HeartDisease target values cannot be missing.")

    for column, allowed_values in CATEGORICAL_VALUES.items():
        observed_values = set(validated[column].dropna().unique())
        invalid_values = observed_values - allowed_values
        if invalid_values:
            raise ValueError(
                f"Unexpected values in {column}: "
                f"{sorted(invalid_values, key=repr)}."
            )

    for column in NUMERIC_COLUMNS:
        dtype = validated[column].dtype
        if not is_numeric_dtype(dtype) or is_bool_dtype(dtype):
            raise TypeError(f"{column} must contain numeric values.")
        values = validated[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains an infinite value.")
        if column in INTEGER_COLUMNS and not np.equal(np.mod(values, 1), 0).all():
            raise ValueError(f"{column} must contain whole-number values.")

    for column in ("Age", "MaxHR"):
        if validated[column].dropna().le(0).any():
            raise ValueError(f"{column} values must be greater than zero.")
    for column in ("RestingBP", "Cholesterol"):
        if validated[column].dropna().lt(0).any():
            raise ValueError(f"{column} values cannot be negative.")
    for column in ("FastingBS", "HeartDisease"):
        invalid_values = set(validated[column].dropna().unique()) - {0, 1}
        if invalid_values:
            raise ValueError(f"{column} must contain only 0 or 1.")

    return validated


def mark_zero_cholesterol_missing(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where zero cholesterol sentinels are represented as missing."""
    cleaned = data.copy()
    cleaned.loc[cleaned["Cholesterol"].eq(0), "Cholesterol"] = np.nan
    return cleaned


def exclude_zero_resting_bp(data: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Return a copy without rows whose resting blood pressure is zero."""
    invalid_rows = data["RestingBP"].eq(0)
    cleaned = data.loc[~invalid_rows].copy().reset_index(drop=True)
    if cleaned.empty:
        raise ValueError("No rows remain after excluding zero RestingBP records.")
    return cleaned, int(invalid_rows.sum())


def validate_and_clean_heart_data(data: pd.DataFrame) -> pd.DataFrame:
    """Validate source data, then apply the documented sentinel-value handling."""
    cleaned = validate_heart_data(data)
    cleaned = mark_zero_cholesterol_missing(cleaned)
    cleaned, _ = exclude_zero_resting_bp(cleaned)

    fully_missing_features = [
        column for column in FEATURE_COLUMNS if cleaned[column].isna().all()
    ]
    if fully_missing_features:
        raise ValueError(
            "These features are entirely missing after cleaning: "
            f"{fully_missing_features}."
        )
    return cleaned
