from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.utils.utils import save_model

MODEL_REGISTRY: dict[str, Any] = {
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "decision_tree": DecisionTreeClassifier(random_state=42),
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
}


def prepare_training_data(
    df: pd.DataFrame, target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare a classification dataset for model training.

    This helper converts categorical feature columns into numeric features using
    pandas one-hot encoding so the model pipeline remains reusable.

    Args:
        df: Input DataFrame.
        target_column: Column name used as the prediction target.

    Returns:
        A tuple of feature matrix and target series.
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' does not exist in the dataset."
        )

    features = df.drop(columns=[target_column])
    target = df[target_column]

    features = pd.get_dummies(features, drop_first=False)

    return features, target


def evaluate_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Train a model and compute standard classification metrics.

    Args:
        model: An instantiated sklearn classifier.
        X_train: Training feature matrix.
        y_train: Training target values.
        X_test: Test feature matrix.
        y_test: Test target values.

    Returns:
        A dictionary containing prediction metrics and confusion matrix.
    """
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    return {
        "model": model,
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "precision": round(
            float(
                precision_score(
                    y_test, predictions, average="weighted", zero_division=0
                )
            ),
            4,
        ),
        "recall": round(
            float(
                recall_score(y_test, predictions, average="weighted", zero_division=0)
            ),
            4,
        ),
        "f1": round(
            float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions),
    }


def compare_models(
    df: pd.DataFrame,
    target_column: str,
    test_size: float = 0.2,
    random_state: int = 42,
    save_path: str | Path = "models/best_model.joblib",
) -> dict[str, Any]:
    """Train multiple models, compare them, and save the best one.

    Args:
        df: Input DataFrame for classification.
        target_column: Target column to predict.
        test_size: Proportion of the dataset reserved for testing.
        random_state: Random seed for reproducibility.
        save_path: File path for the best saved model.

    Returns:
        A dictionary with the comparison results and the best model information.
    """
    X, y = prepare_training_data(df, target_column)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    results: list[dict[str, Any]] = []

    for name, estimator in MODEL_REGISTRY.items():
        metric_result = evaluate_model(estimator, X_train, y_train, X_test, y_test)
        metric_result["model_name"] = name
        results.append(metric_result)

    # Choose the best model by F1 score, then accuracy.
    best_result = max(results, key=lambda item: (item["f1"], item["accuracy"]))

    output_path = Path(save_path)
    save_model(best_result["model"], output_path)

    comparison = {
        "results": results,
        "best_model": {
            "name": best_result["model_name"],
            "path": str(output_path),
            "accuracy": best_result["accuracy"],
            "precision": best_result["precision"],
            "recall": best_result["recall"],
            "f1": best_result["f1"],
            "confusion_matrix": best_result["confusion_matrix"].tolist(),
        },
    }

    return comparison
