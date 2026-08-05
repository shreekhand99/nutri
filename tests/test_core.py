from __future__ import annotations

import pandas as pd

from src.data.dataset import load_dataset, check_missing_values, check_duplicates
from src.data.preprocess import (
    handle_missing_values,
    remove_duplicates,
    encode_categorical_columns,
    scale_numerical_features,
    engineer_features,
    save_processed_dataset,
)
from src.models.predict import predict_meal_category
from src.models.recommend import recommend_meals
from src.utils.nutrition import calculate_bmi, calculate_bmr, calculate_nutrition_plan
from src.utils.utils import load_model, save_model


def test_bmi_calculation():
    bmi = calculate_bmi(weight_kg=70, height_cm=170)
    assert bmi == 24.22


def test_recommendation_engine_returns_top_items():
    sample_df = pd.DataFrame(
        [
            {
                "title": "Indian Lentil Bowl",
                "ingredients": "lentils, rice, curry, tomato",
                "cuisine": "Indian",
                "meal_type": "Dinner",
                "diet_preference": "Vegetarian",
                "goal": "Weight Loss",
                "calories": 420,
                "protein": 18,
                "budget": 8,
            },
            {
                "title": "Italian Pasta Salad",
                "ingredients": "pasta, olive oil, basil, tomato",
                "cuisine": "Italian",
                "meal_type": "Lunch",
                "diet_preference": "Vegetarian",
                "goal": "Maintenance",
                "calories": 510,
                "protein": 14,
                "budget": 10,
            },
            {
                "title": "Chicken Rice Bowl",
                "ingredients": "chicken, rice, vegetables, soy",
                "cuisine": "Asian",
                "meal_type": "Dinner",
                "diet_preference": "High Protein",
                "goal": "Weight Gain",
                "calories": 600,
                "protein": 35,
                "budget": 12,
            },
        ]
    )

    preferences = {
        "goal": "Weight Loss",
        "cuisine": "Indian",
        "diet_preference": "Vegetarian",
        "calories": 450,
        "protein": 20,
        "budget": 9,
    }

    recommendations = recommend_meals(sample_df, preferences, top_n=2)

    assert len(recommendations) == 2
    assert recommendations[0]["title"] == "Indian Lentil Bowl"
    assert "recommendation_score" in recommendations[0]
    assert "explanation" in recommendations[0]


def test_prediction_module_returns_structured_result(tmp_path):
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    X = [[1, 0], [0, 1], [1, 1], [0, 0]]
    y = ["breakfast", "lunch", "dinner", "snack"]
    model = RandomForestClassifier(random_state=42)
    model.fit(X, y)

    model_path = tmp_path / "model.joblib"
    joblib.dump(model, model_path)

    result = predict_meal_category(model_path, {"feature_1": 1, "feature_2": 0})

    assert "prediction" in result
    assert "confidence" in result
    assert isinstance(result["confidence"], float)


def test_preprocessing_helpers_work_on_sample_df():
    df = pd.DataFrame(
        {
            "name": ["Cake", "Cake", "Soup"],
            "category": ["Snack", "Snack", "Meal"],
            "calories": [200, 200, None],
            "protein": [5, 5, 10],
        }
    )

    handled = handle_missing_values(df)
    deduped = remove_duplicates(handled)
    encoded = encode_categorical_columns(deduped)
    scaled = scale_numerical_features(encoded)
    engineered = engineer_features(scaled)

    assert handled.isna().sum().sum() == 0
    assert deduped.shape[0] == 2
    assert "name_Cake" in encoded.columns
    assert "name_Soup" in encoded.columns
    assert scaled["calories"].std() >= 0
    assert "macro_sum" in engineered.columns


def test_data_loading_and_cleaning_helpers(tmp_path):
    csv_path = tmp_path / "dataset.csv"
    pd.DataFrame(
        {
            "title": ["Meal A", "Meal A", "Meal B"],
            "calories": [300, 300, 400],
        }
    ).to_csv(csv_path, index=False)

    df = load_dataset(csv_path)
    missing = check_missing_values(df)
    duplicates = check_duplicates(df)

    assert df.shape[0] == 3
    assert missing.empty
    assert duplicates == 1


def test_model_loading_and_saving(tmp_path):
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    model = RandomForestClassifier(random_state=42)
    model_path = tmp_path / "saved_model.joblib"
    save_model(model, model_path)
    loaded_model = load_model(model_path)

    assert loaded_model is not None
    assert isinstance(loaded_model, RandomForestClassifier)


def test_preprocessed_dataset_can_be_saved(tmp_path):
    df = pd.DataFrame({"calories": [300, 400], "protein": [10, 15]})
    save_processed_dataset(df, tmp_path / "processed.csv")

    assert (tmp_path / "processed.csv").exists()
