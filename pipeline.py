from __future__ import annotations

from typing import Any

from prefect import flow, task

from train import evaluate_and_save, load_data, prepare_splits, train_models


@task(name="Data loading")
def load_traffic_data():
    return load_data()


@task(name="Data preprocessing")
def preprocess_traffic_data(data):
    return prepare_splits(data)


@task(name="Model training")
def train_traffic_models(splits: dict[str, Any]):
    return train_models(splits)


@task(name="Model evaluation")
def evaluate_traffic_models(training: dict[str, Any], splits: dict[str, Any]):
    result = evaluate_and_save(training, splits)
    return {
        "best_model_name": result["best_model_name"],
        "validation_metrics": result["validation_metrics"],
        "test_metrics": result["test_metrics"],
        "model_path": result["model_path"],
    }


@flow(name="Traffic congestion classification")
def traffic_congestion_flow():
    data = load_traffic_data()
    splits = preprocess_traffic_data(data)
    training = train_traffic_models(splits)
    result = evaluate_traffic_models(training, splits)
    print(f"Selected {result['best_model_name']} (validation macro-F1)")
    print(f"Independent test metrics: {result['test_metrics']}")
    return result


if __name__ == "__main__":
    traffic_congestion_flow()
