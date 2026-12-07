from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import app
from train import (
    DATA_PATH,
    TARGET_COLUMN,
    create_models,
    load_data,
    make_pipeline,
    prepare_splits,
    run_training,
)


@pytest.fixture(scope="session")
def trained_result():
    return run_training()


def test_dataset_and_target_are_available():
    assert DATA_PATH.is_file()
    data = load_data()
    assert TARGET_COLUMN in data.columns
    assert data[TARGET_COLUMN].nunique() == 3


def test_preprocessing_creates_stratified_splits():
    data = load_data()
    splits = prepare_splits(data)
    assert (
        len(splits["X_train"])
        + len(splits["X_validation"])
        + len(splits["X_test"])
        == len(data)
    )
    assert set(splits["y_train"].unique()) == set(splits["y_validation"].unique())
    assert set(splits["y_train"].unique()) == set(splits["y_test"].unique())
    assert splits["X_train"].isna().sum().sum() == 0


def test_preprocessing_imputes_missing_numeric_and_categorical_features():
    splits = prepare_splits(load_data())
    features = splits["X_train"].copy()
    features.iloc[0, features.columns.get_loc("rainfall_mm")] = float("nan")
    features.iloc[0, features.columns.get_loc("day_type")] = None
    pipeline = make_pipeline(create_models()["Logistic Regression"], features)
    pipeline.fit(features, splits["y_train"])
    predictions = pipeline.predict(splits["X_validation"].head())
    assert len(predictions) == 5


def test_both_models_train_and_return_valid_predictions(trained_result):
    assert set(trained_result["validation_metrics"]) == {
        "Logistic Regression",
        "Random Forest",
    }
    assert set(trained_result["training"]["models"]) == {
        "Logistic Regression",
        "Random Forest",
    }
    for pipeline in trained_result["training"]["models"].values():
        predictions = pipeline.predict(pd.DataFrame([{
            "hour_of_day": 3,
            "day_type": "weekday",
            "rainfall_mm": 14.4,
            "vehicle_count": 797.0,
            "road_type": "arterial",
            "signal_wait_seconds": 52.2,
        }]))
        assert predictions[0] in {"low", "moderate", "high"}
    assert Path(trained_result["model_path"]).is_file()


def test_selected_model_meets_configurable_macro_f1_threshold(trained_result):
    try:
        threshold = float(os.environ.get("MIN_MACRO_F1", "0.55"))
    except ValueError as error:
        raise ValueError("MIN_MACRO_F1 must be a number between 0 and 1.") from error
    if not 0 <= threshold <= 1:
        raise ValueError("MIN_MACRO_F1 must be a number between 0 and 1.")
    assert trained_result["test_metrics"]["macro_f1"] >= threshold


def test_fastapi_prediction_endpoint_uses_dataset_features(trained_result):
    client = TestClient(app)
    response = client.post(
        "/predict",
        json={
            "hour_of_day": 3,
            "day_type": "weekday",
            "rainfall_mm": 14.4,
            "vehicle_count": 797.0,
            "road_type": "arterial",
            "signal_wait_seconds": 52.2,
        },
    )
    assert response.status_code == 200
    assert response.json()["congestion_level"] in {"low", "moderate", "high"}
