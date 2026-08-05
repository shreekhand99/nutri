from __future__ import annotations

from pathlib import Path
from typing import Iterable, Union

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils.utils import save_csv

FilePath = Union[str, Path]


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    categorical_strategy: str = "most_frequent",
) -> pd.DataFrame:
    """Fill or drop missing values using reusable column-wise strategies.

    Args:
        df: Input DataFrame.
        strategy: Imputation strategy for numerical columns.
        categorical_strategy: Imputation strategy for categorical columns.

    Returns:
        A new DataFrame with missing values handled.
    """
    cleaned_df = df.copy()

    numeric_columns = cleaned_df.select_dtypes(include=["number"]).columns
    categorical_columns = cleaned_df.select_dtypes(exclude=["number"]).columns

    if len(numeric_columns) > 0:
        numeric_imputer = SimpleImputer(strategy=strategy)
        cleaned_df[numeric_columns] = numeric_imputer.fit_transform(
            cleaned_df[numeric_columns]
        )

    if len(categorical_columns) > 0:
        categorical_imputer = SimpleImputer(strategy=categorical_strategy)
        cleaned_df[categorical_columns] = categorical_imputer.fit_transform(
            cleaned_df[categorical_columns]
        )

    return cleaned_df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows while preserving the original column structure.

    Args:
        df: Input DataFrame.

    Returns:
        A duplicate-free DataFrame.
    """
    return df.drop_duplicates().reset_index(drop=True)


def encode_categorical_columns(
    df: pd.DataFrame,
    categorical_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """One-hot encode categorical columns.

    Args:
        df: Input DataFrame.
        categorical_columns: Optional explicit list of categorical columns.

    Returns:
        A DataFrame where categorical variables are encoded.
    """
    encoded_df = df.copy()

    if categorical_columns is None:
        categorical_columns = encoded_df.select_dtypes(
            exclude=["number"]
        ).columns.tolist()

    categorical_columns = list(categorical_columns)

    if not categorical_columns:
        return encoded_df

    other_columns = [
        col for col in encoded_df.columns if col not in categorical_columns
    ]

    # One-hot encoding is applied to the selected columns only.
    encoded = pd.get_dummies(
        encoded_df[categorical_columns], columns=categorical_columns, drop_first=False
    )
    return pd.concat([encoded_df[other_columns], encoded], axis=1)


def scale_numerical_features(
    df: pd.DataFrame,
    numerical_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Standardize numerical features using z-score scaling.

    Args:
        df: Input DataFrame.
        numerical_columns: Optional explicit list of numerical columns.

    Returns:
        A DataFrame with scaled numerical columns.
    """
    scaled_df = df.copy()

    if numerical_columns is None:
        numerical_columns = scaled_df.select_dtypes(include=["number"]).columns.tolist()

    numerical_columns = list(numerical_columns)

    if not numerical_columns:
        return scaled_df

    scaler = StandardScaler()
    scaled_df[numerical_columns] = scaler.fit_transform(scaled_df[numerical_columns])
    return scaled_df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple reusable feature engineering additions.

    This function is intentionally generic and can be extended with domain-specific
    logic later. It creates basic derived features that are commonly useful.

    Args:
        df: Input DataFrame.

    Returns:
        A DataFrame with engineered features appended.
    """
    engineered_df = df.copy()

    nutrient_candidates = ["protein", "fat", "carbohydrates"]
    available_nutrients = [
        column for column in nutrient_candidates if column in engineered_df.columns
    ]

    if available_nutrients:
        engineered_df["macro_sum"] = (
            engineered_df[available_nutrients].fillna(0).sum(axis=1)
        )

    return engineered_df


def save_processed_dataset(df: pd.DataFrame, output_path: FilePath) -> None:
    """Save the processed DataFrame to disk.

    Args:
        df: Processed DataFrame.
        output_path: Destination path for the cleaned dataset.
    """
    output_path = Path(output_path)
    save_csv(df, output_path)


def build_preprocessing_pipeline(
    df: pd.DataFrame,
    numerical_columns: Iterable[str] | None = None,
    categorical_columns: Iterable[str] | None = None,
) -> Pipeline:
    """Build a reusable sklearn preprocessing pipeline.

    Args:
        df: Input DataFrame.
        numerical_columns: Numeric column names.
        categorical_columns: Categorical column names.

    Returns:
        A configured sklearn Pipeline object.
    """
    if numerical_columns is None:
        numerical_columns = df.select_dtypes(include=["number"]).columns.tolist()

    if categorical_columns is None:
        categorical_columns = df.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_columns),
            ("cat", categorical_transformer, categorical_columns),
        ]
    )

    return Pipeline(steps=[("preprocessor", preprocessor)])
