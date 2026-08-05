from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_recipe_text(row: pd.Series) -> str:
    """Create a combined text representation for content-based matching.

    This function turns structured recipe metadata into a single document
    that can be vectorized with TF-IDF.
    """
    title = str(row.get("title", ""))
    ingredients = str(row.get("ingredients", ""))
    cuisine = str(row.get("cuisine", ""))
    dish_type = str(row.get("meal_type", ""))
    diet = str(row.get("diet_preference", ""))
    goal = str(row.get("goal", ""))

    return " ".join(
        [
            title,
            ingredients,
            cuisine,
            dish_type,
            diet,
            goal,
        ]
    )


def build_user_profile(preferences: dict[str, Any]) -> str:
    """Convert user preferences into a searchable text profile."""
    goal = str(preferences.get("goal", ""))
    cuisine = str(preferences.get("cuisine", ""))
    diet = str(preferences.get("diet_preference", ""))
    calories = str(preferences.get("calories", ""))
    protein = str(preferences.get("protein", ""))

    return " ".join([goal, cuisine, diet, calories, protein])


def prepare_recommendation_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, TfidfVectorizer, np.ndarray]:
    """Prepare the recipe corpus and compute the TF-IDF matrix.

    Args:
        df: Recipe DataFrame.

    Returns:
        Tuple containing the enriched DataFrame, the fitted vectorizer,
        and the TF-IDF feature matrix.
    """
    working_df = df.copy()
    working_df["recipe_text"] = working_df.apply(build_recipe_text, axis=1)

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(working_df["recipe_text"].fillna(""))

    return working_df, vectorizer, matrix


def _score_recipe(
    row: Any,
    preferences: dict[str, Any],
    cosine_score: float,
) -> tuple[float, str]:
    """Score one recipe using content similarity and preference matching."""
    preferred_calories = float(preferences.get("calories", 0) or 0)
    preferred_protein = float(preferences.get("protein", 0) or 0)
    preferred_budget = float(preferences.get("budget", 0) or 0)
    preferred_cuisine = str(preferences.get("cuisine", "")).strip().lower()
    preferred_diet = str(preferences.get("diet_preference", "")).strip().lower()

    recipe_calories = float(getattr(row, "calories", 0) or 0)
    recipe_protein = float(getattr(row, "protein", 0) or 0)
    recipe_budget = float(getattr(row, "budget", 0) or 0)
    recipe_cuisine = str(getattr(row, "cuisine", "")).strip().lower()
    recipe_diet = str(getattr(row, "diet_preference", "")).strip().lower()

    calorie_component = (
        1.0
        if preferred_calories == 0
        else max(
            0.0,
            1 - abs(recipe_calories - preferred_calories) / max(preferred_calories, 1),
        )
    )
    protein_component = (
        1.0
        if preferred_protein == 0
        else max(
            0.0, 1 - abs(recipe_protein - preferred_protein) / max(preferred_protein, 1)
        )
    )
    budget_component = (
        1.0
        if preferred_budget == 0
        else max(
            0.0, 1 - abs(recipe_budget - preferred_budget) / max(preferred_budget, 1)
        )
    )
    cuisine_component = (
        1.0
        if not preferred_cuisine
        else (1.0 if preferred_cuisine == recipe_cuisine else 0.0)
    )
    diet_component = (
        1.0 if not preferred_diet else (1.0 if preferred_diet == recipe_diet else 0.0)
    )

    weighted_score = (
        0.45 * cosine_score
        + 0.20 * calorie_component
        + 0.15 * protein_component
        + 0.10 * budget_component
        + 0.05 * cuisine_component
        + 0.05 * diet_component
    )

    final_score = round(float(weighted_score * 100), 2)

    explanation_parts = [
        f"Cosine similarity: {round(cosine_score * 100, 2)}%",
    ]

    if preferred_cuisine and preferred_cuisine == recipe_cuisine:
        explanation_parts.append("Matches the requested cuisine preference.")

    if preferred_diet and preferred_diet == recipe_diet:
        explanation_parts.append("Aligns with the requested diet preference.")

    if preferred_calories and recipe_calories <= preferred_calories:
        explanation_parts.append("Fits within the calorie target.")

    if preferred_protein and recipe_protein >= preferred_protein:
        explanation_parts.append("Provides sufficient protein for the target profile.")

    if preferred_budget and recipe_budget <= preferred_budget:
        explanation_parts.append("Stays within the budget range.")

    explanation = " ".join(explanation_parts)
    return final_score, explanation


def recommend_meals(
    df: pd.DataFrame,
    preferences: dict[str, Any],
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Recommend top meals using a content-based approach.

    The recommender combines:
    - TF-IDF vectorization of recipe text
    - cosine similarity against a user profile
    - lightweight preference scoring on calories, protein, budget, cuisine,
      and diet preference

    Args:
        df: Recipe dataset DataFrame.
        preferences: User preferences dictionary.
        top_n: Number of recommendations to return.

    Returns:
        A list of structured recommendation dictionaries.
    """
    cleaned_df = df.copy()

    if "title" not in cleaned_df.columns:
        raise ValueError("Recipe dataset must contain a 'title' column.")

    working_df, vectorizer, matrix = prepare_recommendation_features(cleaned_df)
    profile_text = build_user_profile(preferences)
    profile_vector = vectorizer.transform([profile_text])

    similarity_scores = cosine_similarity(profile_vector, matrix).flatten()
    working_df["similarity_score"] = similarity_scores

    recommendations = []
    for recipe in working_df.itertuples(index=False):
        final_score, explanation = _score_recipe(
            recipe,
            preferences,
            float(getattr(recipe, "similarity_score", 0.0)),
        )
        recommendations.append(
            {
                "title": getattr(recipe, "title", "Unknown"),
                "cuisine": getattr(recipe, "cuisine", "Unknown"),
                "calories": getattr(recipe, "calories", None),
                "protein": getattr(recipe, "protein", None),
                "budget": getattr(recipe, "budget", None),
                "diet_preference": getattr(recipe, "diet_preference", None),
                "recommendation_score": final_score,
                "explanation": explanation,
            }
        )

    recommendations = sorted(
        recommendations,
        key=lambda item: item["recommendation_score"],
        reverse=True,
    )

    return recommendations[:top_n]
