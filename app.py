from __future__ import annotations

import pandas as pd
import streamlit as st

from src.models.recommend import recommend_meals
from src.utils.eda import (
    plot_calories_distribution,
    plot_correlation_heatmap,
    plot_cuisine_distribution,
    plot_missing_values_chart,
    plot_most_common_ingredients,
    plot_protein_distribution,
)
from src.utils.nutrition import calculate_nutrition_plan

st.set_page_config(
    page_title="NutriAI",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Apply a modern dark theme-like styling via Streamlit config.
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
        color: #f8fafc;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stSidebar"] {
        background: #111827;
    }
    div[data-testid="stMetricLabel"] {
        color: #cbd5e1;
    }
    div[data-testid="stMetricValue"] {
        color: #f8fafc;
        font-size: 1.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


PAGES = {
    "🏠 Home": "home",
    "👤 User Profile": "profile",
    "🍽 Recommendations": "recommendations",
    "📊 Dashboard": "dashboard",
    "⭐ Favorites": "favorites",
    "⚙ Settings": "settings",
}


@st.cache_data
def load_demo_dataset() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "title": "Indian Lentil Bowl",
                "cuisine": "Indian",
                "calories": 420,
                "protein": 18,
                "budget": 8,
                "diet_preference": "Vegetarian",
                "ingredients": "lentils, rice, curry, tomato",
            },
            {
                "title": "Chicken Rice Bowl",
                "cuisine": "Asian",
                "calories": 580,
                "protein": 35,
                "budget": 12,
                "diet_preference": "High Protein",
                "ingredients": "chicken, rice, vegetables, soy",
            },
            {
                "title": "Greek Salad",
                "cuisine": "Greek",
                "calories": 350,
                "protein": 16,
                "budget": 9,
                "diet_preference": "Low Carb",
                "ingredients": "salad, feta, olive oil, herbs",
            },
            {
                "title": "Pasta Primavera",
                "cuisine": "Italian",
                "calories": 500,
                "protein": 14,
                "budget": 10,
                "diet_preference": "Vegetarian",
                "ingredients": "pasta, vegetables, olive oil",
            },
        ]
    )


# Sidebar navigation
st.sidebar.title("NutriAI")
selected_page = st.sidebar.radio("Navigate", list(PAGES.keys()))

# Core user profile state
if "user_profile" not in st.session_state:
    st.session_state.user_profile = {
        "goal": "Weight Loss",
        "cuisine": "Indian",
        "diet_preference": "Vegetarian",
        "calories": 450,
        "protein": 20,
        "budget": 9,
    }


def render_home_page() -> None:
    st.title("🏠 Home")
    st.subheader("Smart Meal Planning Assistant")
    st.write(
        "NutriAI helps users discover meals that match their nutrition goals, "
        "budget, and cuisine preferences."
    )

    metric_columns = st.columns(4)
    metrics = [
        ("Recipes", "4"),
        ("Goals Supported", "3"),
        ("Models", "3"),
        ("Status", "Ready"),
    ]
    for column, (label, value) in zip(metric_columns, metrics):
        column.metric(label, value)

    st.markdown("### Project Highlights")
    st.markdown(
        "- Modular ML architecture using Streamlit, Pandas, Scikit-learn, and Plotly\n"
        "- Recommendations driven by content similarity and nutrition preferences\n"
        "- Dashboard visualizations for EDA and nutrition summaries"
    )


def render_profile_page() -> None:
    st.title("👤 User Profile")
    with st.form("profile_form"):
        st.text_input(
            "Goal",
            key="goal",
            value=st.session_state.user_profile["goal"],
        )
        st.text_input(
            "Cuisine",
            key="cuisine",
            value=st.session_state.user_profile["cuisine"],
        )
        st.text_input(
            "Diet Preference",
            key="diet_preference",
            value=st.session_state.user_profile["diet_preference"],
        )
        st.number_input(
            "Calories",
            min_value=0,
            step=10,
            key="calories",
            value=int(st.session_state.user_profile["calories"]),
        )
        st.number_input(
            "Protein",
            min_value=0,
            step=1,
            key="protein",
            value=int(st.session_state.user_profile["protein"]),
        )
        st.number_input(
            "Budget",
            min_value=0,
            step=1,
            key="budget",
            value=int(st.session_state.user_profile["budget"]),
        )

        submitted = st.form_submit_button("Save Profile")
        if submitted:
            st.session_state.user_profile = {
                "goal": st.session_state.goal,
                "cuisine": st.session_state.cuisine,
                "diet_preference": st.session_state.diet_preference,
                "calories": st.session_state.calories,
                "protein": st.session_state.protein,
                "budget": st.session_state.budget,
            }
            st.success("Profile updated successfully.")


def render_recommendations_page() -> None:
    st.title("🍽 Recommendations")
    dataset = load_demo_dataset()

    recommendations = recommend_meals(dataset, st.session_state.user_profile, top_n=10)

    st.subheader("Top Recommendations")
    for idx, item in enumerate(recommendations, start=1):
        with st.expander(
            f"{idx}. {item['title']} — Score: {item['recommendation_score']:.2f}"
        ):
            st.write(f"Cuisine: {item['cuisine']}")
            st.write(f"Calories: {item['calories']}")
            st.write(f"Protein: {item['protein']}")
            st.write(f"Budget: {item['budget']}")
            st.write(f"Diet Preference: {item['diet_preference']}")
            st.write(item["explanation"])


def render_dashboard_page() -> None:
    st.title("📊 Dashboard")
    dataset = load_demo_dataset()

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_calories_distribution(dataset), use_container_width=True)
    with col2:
        st.plotly_chart(plot_protein_distribution(dataset), use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(plot_cuisine_distribution(dataset), use_container_width=True)
    with col4:
        st.plotly_chart(plot_most_common_ingredients(dataset), use_container_width=True)

    col5, col6 = st.columns(2)
    with col5:
        st.plotly_chart(plot_correlation_heatmap(dataset), use_container_width=True)
    with col6:
        st.plotly_chart(plot_missing_values_chart(dataset), use_container_width=True)


def render_favorites_page() -> None:
    st.title("⭐ Favorites")
    st.info("Favorite meals can be saved here in the future.")
    st.write("Current favorites: none")


def render_settings_page() -> None:
    st.title("⚙ Settings")
    st.checkbox("Enable dark theme", value=True)
    st.selectbox("Default goal", ["Weight Loss", "Maintenance", "Weight Gain"])
    st.slider("Default budget", min_value=0, max_value=50, value=10)


PAGE_RENDERERS = {
    "home": render_home_page,
    "profile": render_profile_page,
    "recommendations": render_recommendations_page,
    "dashboard": render_dashboard_page,
    "favorites": render_favorites_page,
    "settings": render_settings_page,
}


if selected_page in PAGES:
    page_key = PAGES[selected_page]
    PAGE_RENDERERS[page_key]()


# Show nutrition plan summary at the bottom for quick feedback.
st.markdown("---")
st.subheader("Current Nutrition Snapshot")
plan = calculate_nutrition_plan(
    weight_kg=70,
    height_cm=170,
    age=22,
    gender="male",
    activity_level="moderate",
    goal="maintenance",
)
st.json(plan)
