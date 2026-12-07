from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "set3_traffic_congestion.csv"
OUTPUT_DIR = ROOT / "outputs"
MODEL_PATH = ROOT / "model.pkl"
TARGET_COLUMN = "congestion_level"
RANDOM_STATE = 42


def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    """Load, deduplicate, and validate the traffic dataset."""
    data = pd.read_csv(path)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain target column {TARGET_COLUMN!r}.")
    data = data.drop_duplicates().dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    if data.empty:
        raise ValueError("No rows with a valid congestion target remain.")
    return data


def prepare_splits(data: pd.DataFrame) -> dict[str, Any]:
    """Create stratified 60/20/20 train, validation, and test partitions."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must contain target column {TARGET_COLUMN!r}.")
    features = data.drop(columns=TARGET_COLUMN)
    target = data[TARGET_COLUMN]
    if target.nunique() < 2 or target.value_counts().min() < 3:
        raise ValueError("Each target class needs at least three rows for stratified splits.")

    X_train_validation, X_test, y_train_validation, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_validation,
        y_train_validation,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_validation,
    )
    return {
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
    }


def make_preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )
    return ColumnTransformer(transformers=transformers)


def make_pipeline(estimator: Any, features: pd.DataFrame) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(features)),
            ("classifier", clone(estimator)),
        ]
    )


def create_models() -> dict[str, Any]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }


def calculate_metrics(y_true: pd.Series, y_pred: Any) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def _configure_mlflow() -> None:
    tracking_uri = os.environ.get(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}",
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Traffic_Congestion")


def train_models(splits: dict[str, Any]) -> dict[str, Any]:
    """Fit and track both classifiers using training data; score on validation data."""
    _configure_mlflow()
    OUTPUT_DIR.mkdir(exist_ok=True)
    fitted_models: dict[str, Pipeline] = {}
    validation_metrics: dict[str, dict[str, float]] = {}
    estimators = create_models()

    for model_name, estimator in estimators.items():
        pipeline = make_pipeline(estimator, splits["X_train"])
        with mlflow.start_run(run_name=model_name.replace(" ", "_").lower()):
            mlflow.log_param("model_name", model_name)
            mlflow.log_params({key: str(value) for key, value in estimator.get_params().items()})
            pipeline.fit(splits["X_train"], splits["y_train"])
            predictions = pipeline.predict(splits["X_validation"])
            metrics = calculate_metrics(splits["y_validation"], predictions)
            mlflow.log_metrics(metrics)

            matrix = confusion_matrix(
                splits["y_validation"], predictions, labels=pipeline.classes_
            )
            figure, axis = plt.subplots(figsize=(6, 5))
            image = axis.imshow(matrix, cmap="Blues")
            figure.colorbar(image, ax=axis)
            axis.set(
                xticks=range(len(pipeline.classes_)),
                yticks=range(len(pipeline.classes_)),
                xticklabels=pipeline.classes_,
                yticklabels=pipeline.classes_,
                xlabel="Predicted",
                ylabel="Actual",
                title=f"{model_name} — validation confusion matrix",
            )
            figure.tight_layout()
            artifact_name = model_name.lower().replace(" ", "_") + "_cm.png"
            artifact_path = OUTPUT_DIR / artifact_name
            figure.savefig(artifact_path, dpi=150)
            plt.close(figure)
            mlflow.log_artifact(str(artifact_path), artifact_path="confusion_matrices")
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                serialization_format="pickle",
            )

        fitted_models[model_name] = pipeline
        validation_metrics[model_name] = metrics

    return {
        "models": fitted_models,
        "estimators": estimators,
        "validation_metrics": validation_metrics,
    }


def evaluate_and_save(
    training: dict[str, Any],
    splits: dict[str, Any],
    model_path: Path | str = MODEL_PATH,
) -> dict[str, Any]:
    """Select by validation macro-F1, refit on train+validation, and score held-out test."""
    validation_metrics = training["validation_metrics"]
    best_model_name = max(
        validation_metrics,
        key=lambda name: validation_metrics[name]["macro_f1"],
    )
    X_train_validation = pd.concat(
        [splits["X_train"], splits["X_validation"]], ignore_index=True
    )
    y_train_validation = pd.concat(
        [splits["y_train"], splits["y_validation"]], ignore_index=True
    )
    final_model = make_pipeline(
        training["estimators"][best_model_name], X_train_validation
    )
    final_model.fit(X_train_validation, y_train_validation)
    test_predictions = final_model.predict(splits["X_test"])
    test_metrics = calculate_metrics(splits["y_test"], test_predictions)

    matrix = confusion_matrix(
        splits["y_test"], test_predictions, labels=final_model.classes_
    )
    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(final_model.classes_)),
        yticks=range(len(final_model.classes_)),
        xticklabels=final_model.classes_,
        yticklabels=final_model.classes_,
        xlabel="Predicted",
        ylabel="Actual",
        title=f"{best_model_name} — independent test confusion matrix",
    )
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "selected_model_test_cm.png", dpi=150)
    plt.close(figure)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    return {
        "best_model_name": best_model_name,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "model_path": str(model_path),
        "model": final_model,
    }


def run_training(data: pd.DataFrame | None = None) -> dict[str, Any]:
    data = load_data() if data is None else data
    splits = prepare_splits(data)
    training = train_models(splits)
    evaluation = evaluate_and_save(training, splits)
    return {**evaluation, "training": training}


def main() -> None:
    result = run_training()
    print("\nValidation comparison:")
    print(pd.DataFrame(result["validation_metrics"]).T.to_string(float_format="%.4f"))
    print(f"\nSelected by validation macro-F1: {result['best_model_name']}")
    print("Independent test metrics:")
    print(pd.Series(result["test_metrics"]).to_string(float_format="%.4f"))
    print(f"\nSaved fitted pipeline to {result['model_path']}")


if __name__ == "__main__":
    main()
