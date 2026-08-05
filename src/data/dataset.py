from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd

FilePath = Union[str, Path]


def load_dataset(file_path: FilePath) -> pd.DataFrame:
    """Load a CSV dataset into a pandas DataFrame."""
    return pd.read_csv(file_path)


def display_basic_information(df: pd.DataFrame) -> None:
    """Display the main structural information of the dataset."""
    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nDataset info:")
    df.info()


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Return the count of missing values by column."""
    missing_values = df.isna().sum()
    return missing_values[missing_values > 0]


def check_duplicates(df: pd.DataFrame) -> int:
    """Return the number of duplicate rows in the dataset."""
    return int(df.duplicated().sum())


def display_feature_types(df: pd.DataFrame) -> pd.Series:
    """Return and print the dtype of each feature."""
    feature_types = df.dtypes
    print("\nFeature types:")
    print(feature_types)
    return feature_types


def save_cleaned_copy(df: pd.DataFrame, output_path: FilePath) -> pd.DataFrame:
    """Create and save a cleaned copy of the dataset."""
    cleaned_df = df.copy()
    cleaned_df = cleaned_df.drop_duplicates(ignore_index=True)
    cleaned_df.to_csv(output_path, index=False)
    return cleaned_df


def inspect_dataset(file_path: FilePath) -> dict[str, object]:
    """Convenience wrapper to run all dataset inspection steps."""
    df = load_dataset(file_path)

    return {
        "dataframe": df,
        "shape": df.shape,
        "missing_values": check_missing_values(df),
        "duplicate_count": check_duplicates(df),
        "feature_types": display_feature_types(df),
    }
