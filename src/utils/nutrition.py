from __future__ import annotations

from typing import Literal

Gender = Literal["male", "female"]
ActivityLevel = Literal["sedentary", "light", "moderate", "active", "very_active"]
Goal = Literal["loss", "maintenance", "gain"]


ACTIVITY_MULTIPLIERS: dict[ActivityLevel, float] = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "active": 1.725,
    "very_active": 1.9,
}


GOAL_ADJUSTMENTS: dict[Goal, float] = {
    "loss": -0.20,
    "maintenance": 0.00,
    "gain": 0.15,
}


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """Calculate Body Mass Index (BMI).

    Args:
        weight_kg: Body weight in kilograms.
        height_cm: Body height in centimeters.

    Returns:
        BMI value as a float.
    """
    height_m = height_cm / 100
    return round(weight_kg / (height_m**2), 2)


def get_bmi_category(bmi: float) -> dict[str, str]:
    """Classify BMI into health categories.

    Args:
        bmi: BMI value as a float.

    Returns:
        Dictionary with 'category', 'color', and 'advice' keys.
    """
    if bmi < 18.5:
        return {
            "category": "Underweight",
            "color": "#3498db",
            "advice": "Consider increasing calorie intake with nutritious foods.",
        }
    elif bmi < 25:
        return {
            "category": "Normal",
            "color": "#2ecc71",
            "advice": "Great! Maintain your current healthy weight.",
        }
    elif bmi < 30:
        return {
            "category": "Overweight",
            "color": "#f39c12",
            "advice": "Focus on balanced diet and regular exercise.",
        }
    else:
        return {
            "category": "Obese",
            "color": "#e74c3c",
            "advice": "Consult a healthcare professional for a personalized plan.",
        }


def calculate_bmr(
    weight_kg: float, height_cm: float, age: int, gender: Gender
) -> float:
    """Calculate Basal Metabolic Rate (BMR) using the Mifflin-St Jeor equation.

    Args:
        weight_kg: Body weight in kilograms.
        height_cm: Body height in centimeters.
        age: Age in years.
        gender: User gender, either "male" or "female".

    Returns:
        BMR value in kcal/day.
    """
    if gender == "male":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    elif gender == "female":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    else:
        raise ValueError("Gender must be either 'male' or 'female'.")

    return round(bmr, 2)


def calculate_daily_calorie_requirement(
    weight_kg: float,
    height_cm: float,
    age: int,
    gender: Gender,
    activity_level: ActivityLevel,
    goal: Goal,
) -> dict[str, float]:
    """Estimate daily calorie requirement based on BMR, activity, and goal.

    Args:
        weight_kg: Body weight in kilograms.
        height_cm: Body height in centimeters.
        age: Age in years.
        gender: User gender.
        activity_level: Physical activity level.
        goal: One of "loss", "maintenance", or "gain".

    Returns:
        A structured dictionary containing the required calorie values.
    """
    bmr = calculate_bmr(weight_kg, height_cm, age, gender)
    activity_multiplier = ACTIVITY_MULTIPLIERS[activity_level]
    goal_adjustment = GOAL_ADJUSTMENTS[goal]

    maintenance_calories = round(bmr * activity_multiplier, 2)
    target_calories = round(maintenance_calories * (1 + goal_adjustment), 2)

    return {
        "bmr": bmr,
        "maintenance_calories": maintenance_calories,
        "target_calories": target_calories,
        "goal_adjustment_percent": round(goal_adjustment * 100, 2),
    }


def calculate_protein_requirement(
    weight_kg: float, goal: Goal = "maintenance"
) -> float:
    """Estimate daily protein requirement in grams.

    Args:
        weight_kg: Body weight in kilograms.
        goal: Fitness goal used to adjust protein intake.

    Returns:
        Recommended protein intake in grams per day.
    """
    base_protein = weight_kg * 1.8
    if goal == "loss":
        base_protein += 0.2 * weight_kg
    elif goal == "gain":
        base_protein += 0.3 * weight_kg

    return round(base_protein, 2)


def calculate_fat_requirement(weight_kg: float, goal: Goal = "maintenance") -> float:
    """Estimate daily fat requirement in grams.

    Args:
        weight_kg: Body weight in kilograms.
        goal: Fitness goal used to adjust fat intake.

    Returns:
        Recommended fat intake in grams per day.
    """
    base_fat = weight_kg * 0.8
    if goal == "loss":
        base_fat -= 0.1 * weight_kg
    elif goal == "gain":
        base_fat += 0.1 * weight_kg

    return round(max(base_fat, 0), 2)


def calculate_carb_requirement(
    weight_kg: float,
    height_cm: float,
    age: int,
    gender: Gender,
    activity_level: ActivityLevel,
    goal: Goal,
) -> float:
    """Estimate daily carbohydrate requirement in grams.

    The carb requirement is derived from the calorie target after reserving
    calories for protein and fat.

    Args:
        weight_kg: Body weight in kilograms.
        height_cm: Body height in centimeters.
        age: Age in years.
        gender: User gender.
        activity_level: Activity factor.
        goal: Fitness goal.

    Returns:
        Recommended carbohydrate intake in grams per day.
    """
    calorie_info = calculate_daily_calorie_requirement(
        weight_kg=weight_kg,
        height_cm=height_cm,
        age=age,
        gender=gender,
        activity_level=activity_level,
        goal=goal,
    )

    protein = calculate_protein_requirement(weight_kg, goal=goal)
    fat = calculate_fat_requirement(weight_kg, goal=goal)

    protein_calories = protein * 4
    fat_calories = fat * 9
    remaining_calories = (
        calorie_info["target_calories"] - protein_calories - fat_calories
    )
    carbohydrate_grams = remaining_calories / 4

    return round(max(carbohydrate_grams, 0), 2)


def calculate_nutrition_plan(
    weight_kg: float,
    height_cm: float,
    age: int,
    gender: Gender,
    activity_level: ActivityLevel,
    goal: Goal,
) -> dict[str, float | dict[str, float]]:
    """Return a full structured nutrition plan in one reusable function.

    Returns:
        A dictionary containing BMI, calorie targets, protein, fat, and carbs.
    """
    bmi = calculate_bmi(weight_kg, height_cm)
    calorie_info = calculate_daily_calorie_requirement(
        weight_kg=weight_kg,
        height_cm=height_cm,
        age=age,
        gender=gender,
        activity_level=activity_level,
        goal=goal,
    )

    return {
        "bmi": bmi,
        "calories": calorie_info,
        "protein_g": calculate_protein_requirement(weight_kg, goal=goal),
        "fat_g": calculate_fat_requirement(weight_kg, goal=goal),
        "carbohydrates_g": calculate_carb_requirement(
            weight_kg=weight_kg,
            height_cm=height_cm,
            age=age,
            gender=gender,
            activity_level=activity_level,
            goal=goal,
        ),
    }
