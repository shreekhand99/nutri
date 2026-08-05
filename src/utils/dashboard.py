from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def create_bmi_gauge(bmi_value: float) -> go.Figure:
    """Create a reusable BMI gauge chart.

    Args:
        bmi_value: BMI value to visualize.

    Returns:
        A Plotly gauge figure.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=bmi_value,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "BMI"},
            gauge={
                "axis": {"range": [0, 40], "tickwidth": 1, "tickcolor": "darkblue"},
                "bar": {"color": "#22c55e"},
                "steps": [
                    {"range": [0, 18.5], "color": "#38bdf8"},
                    {"range": [18.5, 24.9], "color": "#34d399"},
                    {"range": [24.9, 29.9], "color": "#fbbf24"},
                    {"range": [29.9, 40], "color": "#f87171"},
                ],
            },
        )
    )
    fig.update_layout(height=350)
    return fig


def create_calories_breakdown(df: pd.DataFrame) -> go.Figure:
    """Create a reusable bar chart for calories by meal or recipe.

    Args:
        df: DataFrame containing a numeric `calories` column.

    Returns:
        A Plotly bar chart.
    """
    if "calories" not in df.columns:
        raise ValueError("The dataset must contain a 'calories' column.")

    chart_df = (
        df[["title", "calories"]].copy()
        if "title" in df.columns
        else df[["calories"]].copy()
    )
    chart_df = chart_df.head(10)

    fig = px.bar(
        chart_df,
        x=chart_df.columns[0] if chart_df.shape[1] > 1 else "calories",
        y="calories",
        title="Calories Breakdown",
        color="calories",
    )
    fig.update_layout(height=350)
    return fig


def create_macronutrient_pie_chart(df: pd.DataFrame) -> go.Figure:
    """Create a reusable pie chart showing nutrient proportions.

    Args:
        df: DataFrame containing `protein`, `fat`, and `carbohydrates` columns.

    Returns:
        A Plotly pie figure.
    """
    required_columns = {"protein", "fat", "carbohydrates"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for pie chart: {sorted(missing)}")

    totals = {
        "Protein": float(df["protein"].sum()),
        "Fat": float(df["fat"].sum()),
        "Carbohydrates": float(df["carbohydrates"].sum()),
    }

    fig = px.pie(
        names=list(totals.keys()),
        values=list(totals.values()),
        title="Macronutrient Breakdown",
    )
    fig.update_layout(height=350)
    return fig


def create_recommended_meals_table(recommendations: list[dict[str, Any]]) -> go.Figure:
    """Create a reusable table for recommended meals.

    Args:
        recommendations: A list of recommendation dictionaries.

    Returns:
        A Plotly table figure.
    """
    if not recommendations:
        return go.Figure()

    table_df = pd.DataFrame(recommendations)
    fig = go.Figure(
        data=[
            go.Table(
                header=dict(
                    values=list(table_df.columns),
                    fill_color="#1d4ed8",
                    font=dict(color="white"),
                ),
                cells=dict(
                    values=[table_df[col] for col in table_df.columns],
                    fill_color="#0f172a",
                ),
            )
        ]
    )
    fig.update_layout(height=350, title="Recommended Meals")
    return fig


def create_cuisine_distribution(df: pd.DataFrame) -> go.Figure:
    """Create a reusable bar chart for cuisine distribution.

    Args:
        df: DataFrame containing a `cuisine` column.

    Returns:
        A Plotly bar chart.
    """
    if "cuisine" not in df.columns:
        raise ValueError("The dataset must contain a 'cuisine' column.")

    cuisine_counts = df["cuisine"].value_counts().reset_index()
    cuisine_counts.columns = ["cuisine", "count"]

    fig = px.bar(
        cuisine_counts,
        x="cuisine",
        y="count",
        color="cuisine",
        title="Cuisine Distribution",
    )
    fig.update_layout(height=350)
    return fig


def create_protein_distribution(df: pd.DataFrame) -> go.Figure:
    """Create a reusable histogram for protein distribution.

    Args:
        df: DataFrame containing a `protein` column.

    Returns:
        A Plotly histogram.
    """
    if "protein" not in df.columns:
        raise ValueError("The dataset must contain a 'protein' column.")

    fig = px.histogram(df, x="protein", nbins=20, title="Protein Distribution")
    fig.update_layout(height=350)
    return fig


def create_weekly_nutrition_summary(df: pd.DataFrame) -> go.Figure:
    """Create a reusable weekly nutrition summary chart.

    Args:
        df: DataFrame containing numeric daily nutrition values.

    Returns:
        A Plotly line chart.
    """
    if not {"calories", "protein", "fat", "carbohydrates"}.issubset(df.columns):
        raise ValueError(
            "The dataset must contain calorie, protein, fat, and carbohydrate columns."
        )

    weekly_df = df.copy()
    weekly_df["week"] = range(1, len(weekly_df) + 1)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=weekly_df["week"],
            y=weekly_df["calories"],
            mode="lines+markers",
            name="Calories",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weekly_df["week"],
            y=weekly_df["protein"],
            mode="lines+markers",
            name="Protein",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weekly_df["week"], y=weekly_df["fat"], mode="lines+markers", name="Fat"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=weekly_df["week"],
            y=weekly_df["carbohydrates"],
            mode="lines+markers",
            name="Carbohydrates",
        )
    )
    fig.update_layout(title="Weekly Nutrition Summary", height=350)
    return fig
