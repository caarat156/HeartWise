import pandas as pd
import pytest

from src.heartwise.data_cleaning import (
    exclude_zero_resting_bp,
    mark_zero_cholesterol_missing,
    validate_and_clean_heart_data,
    validate_heart_data,
)


@pytest.fixture
def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [40, 50, 60],
            "Sex": ["M", "F", "M"],
            "ChestPainType": ["ATA", "NAP", "ASY"],
            "RestingBP": [120, 0, 130],
            "Cholesterol": [0, 0, 300],
            "FastingBS": [0, 1, 0],
            "RestingECG": ["Normal", "ST", "LVH"],
            "MaxHR": [150, 130, 110],
            "ExerciseAngina": ["N", "Y", "N"],
            "Oldpeak": [0.0, 1.0, -0.5],
            "ST_Slope": ["Up", "Flat", "Down"],
            "HeartDisease": [0, 1, 1],
        }
    )


def test_zero_values_are_handled_without_clipping_other_features(
    sample_data: pd.DataFrame,
) -> None:
    validated = validate_heart_data(sample_data)
    cholesterol_marked = mark_zero_cholesterol_missing(validated)
    cleaned, removed_count = exclude_zero_resting_bp(cholesterol_marked)
    composed_cleaning = validate_and_clean_heart_data(sample_data)

    assert len(cleaned) == 2
    assert pd.isna(cleaned.loc[0, "Cholesterol"])
    assert cleaned["Cholesterol"].isna().sum() == 1
    assert cleaned.loc[1, "Oldpeak"] == -0.5
    assert not cleaned["RestingBP"].eq(0).any()
    assert removed_count == 1
    pd.testing.assert_frame_equal(cleaned, composed_cleaning)
    assert sample_data["Cholesterol"].eq(0).sum() == 2


def test_missing_feature_values_are_preserved_for_pipeline_imputation(
    sample_data: pd.DataFrame,
) -> None:
    sample_data.loc[0, "Sex"] = None

    cleaned = validate_and_clean_heart_data(sample_data)

    assert cleaned["Sex"].isna().sum() == 1


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("Sex", "X", "Unexpected values in Sex"),
        ("FastingBS", 2, "FastingBS must contain only 0 or 1"),
        ("HeartDisease", 2, "HeartDisease must contain only 0 or 1"),
        ("RestingBP", -1, "RestingBP values cannot be negative"),
        ("Cholesterol", -1, "Cholesterol values cannot be negative"),
        ("Age", 0, "Age values must be greater than zero"),
        ("Age", 40.5, "Age must contain whole-number values"),
        ("MaxHR", float("inf"), "MaxHR contains an infinite value"),
    ],
)
def test_invalid_categories_and_measurements_are_rejected(
    sample_data: pd.DataFrame, column: str, value: object, message: str
) -> None:
    if column in {"Age", "MaxHR"}:
        sample_data[column] = sample_data[column].astype(float)
    sample_data.loc[0, column] = value

    with pytest.raises((TypeError, ValueError), match=message):
        validate_and_clean_heart_data(sample_data)


def test_missing_target_is_rejected(sample_data: pd.DataFrame) -> None:
    sample_data.loc[0, "HeartDisease"] = pd.NA

    with pytest.raises(ValueError, match="target values cannot be missing"):
        validate_and_clean_heart_data(sample_data)


def test_duplicate_rows_are_not_silently_removed(sample_data: pd.DataFrame) -> None:
    duplicated = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="exact duplicate rows"):
        validate_and_clean_heart_data(duplicated)


def test_schema_drift_is_rejected(sample_data: pd.DataFrame) -> None:
    sample_data["NewFeature"] = 1

    with pytest.raises(ValueError, match="unexpected columns"):
        validate_and_clean_heart_data(sample_data)


def test_missing_required_column_is_rejected(sample_data: pd.DataFrame) -> None:
    sample_data = sample_data.drop(columns="MaxHR")

    with pytest.raises(ValueError, match="missing columns"):
        validate_and_clean_heart_data(sample_data)


def test_all_missing_feature_is_rejected(sample_data: pd.DataFrame) -> None:
    sample_data["Cholesterol"] = pd.Series(
        [pd.NA] * len(sample_data), dtype="Float64"
    )

    with pytest.raises(ValueError, match="entirely missing"):
        validate_and_clean_heart_data(sample_data)
