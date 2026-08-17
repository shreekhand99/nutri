"""Progress tracking utilities for user health records."""

from __future__ import annotations

from pathlib import Path
from datetime import datetime

import pandas as pd


PROGRESS_FILE = Path(__file__).parent.parent.parent / "data" / "progress.csv"


def ensure_progress_file_exists() -> None:
    """Create progress.csv if it doesn't exist."""
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not PROGRESS_FILE.exists():
        df = pd.DataFrame(columns=[
            "name",
            "date",
            "age",
            "gender",
            "height_cm",
            "weight_kg",
            "bmi",
            "bmi_category",
            "diet_preference",
        ])
        df.to_csv(PROGRESS_FILE, index=False)


def save_progress_record(
    name: str,
    age: int,
    gender: str,
    height_cm: float,
    weight_kg: float,
    bmi: float,
    bmi_category: str,
    diet_preference: str,
) -> None:
    """Save a user's health record to the progress file.

    Args:
        name: User name.
        age: User age in years.
        gender: User gender (male/female).
        height_cm: User height in centimeters.
        weight_kg: User weight in kilograms.
        bmi: Calculated BMI value.
        bmi_category: BMI category (Underweight/Normal/Overweight/Obese).
        diet_preference: Vegetarian or Non-Vegetarian.
    """
    ensure_progress_file_exists()

    new_record = {
        "name": name,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "age": age,
        "gender": gender,
        "height_cm": height_cm,
        "weight_kg": weight_kg,
        "bmi": bmi,
        "bmi_category": bmi_category,
        "diet_preference": diet_preference,
    }

    if PROGRESS_FILE.stat().st_size == 0:
        df = pd.DataFrame([new_record])
    else:
        df = pd.read_csv(PROGRESS_FILE)
        df = pd.concat([df, pd.DataFrame([new_record])], ignore_index=True)

    df.to_csv(PROGRESS_FILE, index=False)


def load_progress_records(name: str | None = None) -> pd.DataFrame:
    """Load progress records from file.

    Args:
        name: Optional filter by user name. If None, returns all records.

    Returns:
        DataFrame with all or filtered progress records.
    """
    ensure_progress_file_exists()

    if PROGRESS_FILE.stat().st_size == 0:
        return pd.DataFrame(columns=[
            "name",
            "date",
            "age",
            "gender",
            "height_cm",
            "weight_kg",
            "bmi",
            "bmi_category",
            "diet_preference",
        ])

    df = pd.read_csv(PROGRESS_FILE)

    if name:
        df = df[df["name"].str.lower() == name.lower()]

    return df


def get_user_progress_summary(name: str) -> dict[str, float] | None:
    """Get latest progress record for a user.

    Args:
        name: User name.

    Returns:
        Dictionary with latest record or None if no records exist.
    """
    df = load_progress_records(name)
    if df.empty:
        return None
    latest = df.iloc[-1]
    return latest.to_dict()
