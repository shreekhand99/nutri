from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.utils import load_model


def load_trained_model(model_path: str | Path) -> Any:
    """Load a trained scikit-learn model from disk.

    This wrapper keeps the public interface consistent while reusing the
    shared persistence helper in the project utilities module.
    """
    return load_model(model_path)


def prepare_profile_for_prediction(
    profile: dict[str, Any],
    expected_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Convert a user profile dictionary into a model-ready DataFrame.

    Args:
        profile: Dictionary containing user preferences and input features.
        expected_columns: Optional ordered list of columns expected by the model.

    Returns:
        A one-row DataFrame with one-hot compatible columns.
    """
    profile_df = pd.DataFrame([profile])

    if expected_columns is not None:
        for column in expected_columns:
            if column not in profile_df.columns:
                profile_df[column] = 0
        profile_df = profile_df.reindex(columns=expected_columns, fill_value=0)

    profile_df = pd.get_dummies(profile_df, drop_first=False)
    return profile_df


def predict_meal_category(
    model_path: str | Path,
    user_profile: dict[str, Any],
) -> dict[str, Any]:
    """Predict the most suitable meal category for a user profile.

    Args:
        model_path: Path to a saved trained model.
        user_profile: User profile dictionary.

    Returns:
        A structured prediction result containing the label and confidence.
    """
    model = load_trained_model(model_path)
    expected_columns = getattr(model, "feature_names_in_", None)

    if expected_columns is not None:
        expected_columns = list(expected_columns)

    input_df = prepare_profile_for_prediction(
        user_profile, expected_columns=expected_columns
    )

    if expected_columns is not None:
        input_df = input_df.reindex(columns=expected_columns, fill_value=0)

    prediction = model.predict(input_df)[0]
    probabilities = model.predict_proba(input_df)[0]
    confidence = float(max(probabilities))

    return {
        "prediction": prediction,
        "confidence": round(confidence, 4),
    }
