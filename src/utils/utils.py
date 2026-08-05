from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import joblib
import pandas as pd

LOGGER = logging.getLogger("nutriai")
if not LOGGER.handlers:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )


def load_csv(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset into a pandas DataFrame."""
    return pd.read_csv(file_path)


def save_csv(df: pd.DataFrame, file_path: str | Path) -> None:
    """Save a pandas DataFrame as a CSV file."""
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def load_model(model_path: str | Path) -> Any:
    """Load a serialized scikit-learn model with joblib."""
    return joblib.load(model_path)


def save_model(model: Any, model_path: str | Path) -> None:
    """Save a model object to disk using joblib."""
    output_path = Path(model_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)


def validate_required_columns(
    df: pd.DataFrame, required_columns: Iterable[str]
) -> None:
    """Validate whether all required columns exist in a DataFrame."""
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def format_number(value: float, decimals: int = 2) -> str:
    """Format numeric output into a stable string representation."""
    return f"{value:.{decimals}f}"


def get_current_timestamp() -> str:
    """Return the current timestamp in a readable format."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_info(message: str) -> None:
    """Log an informational message using the project logger."""
    LOGGER.info(message)


def log_warning(message: str) -> None:
    """Log a warning message."""
    LOGGER.warning(message)


def log_error(message: str) -> None:
    """Log an error message."""
    LOGGER.error(message)
