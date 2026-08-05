from __future__ import annotations

from pathlib import Path
from typing import Union

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

FilePath = Union[str, Path]


def plot_calories_distribution(
    df: pd.DataFrame, output_path: FilePath | None = None
) -> go.Figure:
    """Create and optionally save a histogram for calories distribution."""
    fig = px.histogram(df, x="calories", nbins=30, title="Calories Distribution")
    if output_path is not None:
        fig.write_html(output_path)
    return fig


def plot_protein_distribution(
    df: pd.DataFrame, output_path: FilePath | None = None
) -> go.Figure:
    """Create and optionally save a histogram for protein distribution."""
    fig = px.histogram(df, x="protein", nbins=30, title="Protein Distribution")
    if output_path is not None:
        fig.write_html(output_path)
    return fig


def plot_cuisine_distribution(
    df: pd.DataFrame, output_path: FilePath | None = None
) -> go.Figure:
    """Create and optionally save a bar chart for cuisine counts."""
    if "cuisine" not in df.columns:
        raise ValueError(
            "Column 'cuisine' is required for cuisine distribution plotting."
        )

    cuisine_counts = df["cuisine"].value_counts().reset_index()
    cuisine_counts.columns = ["cuisine", "count"]

    fig = px.bar(
        cuisine_counts,
        x="cuisine",
        y="count",
        color="cuisine",
        title="Cuisine Distribution",
    )
    if output_path is not None:
        fig.write_html(output_path)
    return fig


def plot_most_common_ingredients(
    df: pd.DataFrame, top_n: int = 10, output_path: FilePath | None = None
) -> go.Figure:
    """Create and optionally save a bar chart of the most common ingredients."""
    if "ingredients" not in df.columns:
        raise ValueError(
            "Column 'ingredients' is required for ingredient frequency plotting."
        )

    ingredient_series = df["ingredients"].dropna().astype(str)
    ingredient_counts = (
        ingredient_series.str.split(",")
        .explode()
        .str.strip()
        .value_counts()
        .head(top_n)
    )
    ingredient_counts = ingredient_counts.reset_index()
    ingredient_counts.columns = ["ingredient", "count"]

    fig = px.bar(
        ingredient_counts,
        x="ingredient",
        y="count",
        color="ingredient",
        title=f"Top {top_n} Most Common Ingredients",
    )
    if output_path is not None:
        fig.write_html(output_path)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, output_path: FilePath | None = None
) -> go.Figure:
    """Create and optionally save a correlation heatmap for numerical columns."""
    numeric_df = df.select_dtypes(include=["number"])
    correlation_matrix = numeric_df.corr()

    fig = px.imshow(
        correlation_matrix,
        color_continuous_scale="RdBu_r",
        title="Correlation Heatmap",
        zmin=-1,
        zmax=1,
    )
    if output_path is not None:
        fig.write_html(output_path)
    return fig


def plot_missing_values_chart(
    df: pd.DataFrame, output_path: FilePath | None = None
) -> go.Figure:
    """Create and optionally save a bar chart for missing values by column."""
    missing_values = df.isna().sum().reset_index()
    missing_values.columns = ["column", "missing_count"]
    missing_values = missing_values[missing_values["missing_count"] > 0]

    fig = px.bar(
        missing_values,
        x="column",
        y="missing_count",
        color="column",
        title="Missing Values by Column",
    )
    if output_path is not None:
        fig.write_html(output_path)
    return fig
