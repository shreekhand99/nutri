"""NutriAI - Smart Nutrition and Meal Planning Assistant.

This app guides users through a 5-step wizard to:
1. Collect profile information (name, age, gender, height, weight)
2. Calculate and display BMI with health category
3. Select dietary preference (vegetarian/non-vegetarian)
4. Get personalized meal recommendations
5. View and track progress over time
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from datetime import datetime

from src.models.recommend import recommend_meals
from src.utils.nutrition import calculate_bmi, get_bmi_category, calculate_nutrition_plan
from src.utils.progress import (
    save_progress_record,
    load_progress_records,
    get_user_progress_summary,
)

st.set_page_config(
    page_title="NutriAI",
    page_icon="🍽️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Apply modern styling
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


# Initialize session state
if "wizard_step" not in st.session_state:
    st.session_state.wizard_step = 1

if "user_data" not in st.session_state:
    st.session_state.user_data = {
        "name": "",
        "age": 25,
        "gender": "Male",
        "height_cm": 170,
        "weight_kg": 70,
        "diet_preference": "Non-Vegetarian",
        "bmi": None,
        "bmi_category": None,
    }


@st.cache_data
def load_demo_dataset() -> pd.DataFrame:
    """Load demo recipe dataset."""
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
                "diet_preference": "Non-Vegetarian",
                "ingredients": "chicken, rice, vegetables, soy",
            },
            {
                "title": "Greek Salad",
                "cuisine": "Greek",
                "calories": 350,
                "protein": 16,
                "budget": 9,
                "diet_preference": "Vegetarian",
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
            {
                "title": "Grilled Fish with Asparagus",
                "cuisine": "Mediterranean",
                "calories": 420,
                "protein": 38,
                "budget": 15,
                "diet_preference": "Non-Vegetarian",
                "ingredients": "fish, asparagus, lemon, olive oil",
            },
            {
                "title": "Tofu Stir Fry",
                "cuisine": "Asian",
                "calories": 380,
                "protein": 22,
                "budget": 10,
                "diet_preference": "Vegetarian",
                "ingredients": "tofu, vegetables, ginger, soy",
            },
            {
                "title": "Beef Tacos",
                "cuisine": "Mexican",
                "calories": 520,
                "protein": 30,
                "budget": 11,
                "diet_preference": "Non-Vegetarian",
                "ingredients": "beef, tortillas, salsa, cheese",
            },
            {
                "title": "Chickpea Curry",
                "cuisine": "Indian",
                "calories": 450,
                "protein": 16,
                "budget": 7,
                "diet_preference": "Vegetarian",
                "ingredients": "chickpeas, onion, tomato, spices",
            },
            {
                "title": "Salmon Teriyaki",
                "cuisine": "Japanese",
                "calories": 480,
                "protein": 40,
                "budget": 14,
                "diet_preference": "Non-Vegetarian",
                "ingredients": "salmon, teriyaki, rice, vegetables",
            },
            {
                "title": "Vegetable Lasagna",
                "cuisine": "Italian",
                "calories": 460,
                "protein": 18,
                "budget": 12,
                "diet_preference": "Vegetarian",
                "ingredients": "pasta, vegetables, ricotta, tomato sauce",
            },
        ]
    )


def render_step_1_profile() -> None:
    """Step 1: Collect user profile information."""
    st.title("👋 Welcome to NutriAI")
    st.subheader("Step 1 of 5: Your Profile")
    st.write("Let's start by learning about you.")

    with st.form("profile_form"):
        st.session_state.user_data["name"] = st.text_input(
            "Your Name",
            value=st.session_state.user_data["name"],
            placeholder="e.g., John Doe",
        )

        col1, col2 = st.columns(2)
        with col1:
            st.session_state.user_data["age"] = st.number_input(
                "Age (years)",
                min_value=10,
                max_value=120,
                value=st.session_state.user_data["age"],
            )
        with col2:
            st.session_state.user_data["gender"] = st.selectbox(
                "Gender",
                ["Male", "Female"],
                index=0 if st.session_state.user_data["gender"] == "Male" else 1,
            )

        st.session_state.user_data["height_cm"] = st.number_input(
            "Height (cm)",
            min_value=100,
            max_value=250,
            value=st.session_state.user_data["height_cm"],
        )

        st.session_state.user_data["weight_kg"] = st.number_input(
            "Weight (kg)",
            min_value=20,
            max_value=250,
            value=st.session_state.user_data["weight_kg"],
            step=0.1,
        )

        col1, col2 = st.columns(2)
        with col1:
            if st.form_submit_button("Next →", use_container_width=True):
                if st.session_state.user_data["name"]:
                    st.session_state.wizard_step = 2
                    st.rerun()
                else:
                    st.error("Please enter your name.")
        with col2:
            st.form_submit_button("Cancel", use_container_width=True, disabled=True)


def render_step_2_bmi() -> None:
    """Step 2: Calculate and display BMI."""
    st.title("📊 Your Health Metrics")
    st.subheader("Step 2 of 5: BMI Analysis")

    height_cm = st.session_state.user_data["height_cm"]
    weight_kg = st.session_state.user_data["weight_kg"]

    # Calculate BMI
    bmi = calculate_bmi(weight_kg, height_cm)
    bmi_info = get_bmi_category(bmi)

    st.session_state.user_data["bmi"] = bmi
    st.session_state.user_data["bmi_category"] = bmi_info["category"]

    # Display metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("BMI", f"{bmi:.1f}", delta=None)
    with col2:
        st.metric("Category", bmi_info["category"])

    # Display BMI category with color-coded info
    st.markdown(f"### {bmi_info['category']}")
    st.info(bmi_info["advice"])

    # BMI scale visualization
    st.markdown("#### BMI Scale")
    st.progress(
        min(max((bmi - 15) / 30, 0), 1),
        text=f"BMI: {bmi:.1f} (15–45 scale)",
    )

    # Category breakdown
    st.markdown("#### BMI Categories Reference")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write("**Underweight**\n< 18.5")
    with col2:
        st.write("**Normal**\n18.5–24.9")
    with col3:
        st.write("**Overweight**\n25–29.9")
    with col4:
        st.write("**Obese**\n≥ 30")

    # Navigation
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 1
            st.rerun()
    with col2:
        st.empty()
    with col3:
        if st.button("Continue →", use_container_width=True):
            st.session_state.wizard_step = 3
            st.rerun()


def render_step_3_diet_preference() -> None:
    """Step 3: Select dietary preference."""
    st.title("🥗 Dietary Preference")
    st.subheader("Step 3 of 5: Choose Your Diet")
    st.write(
        "This helps us recommend meals that match your preferences."
    )

    # Display current profile info
    with st.expander("📋 Your Profile Summary", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Name:** {st.session_state.user_data['name']}")
            st.write(f"**Age:** {st.session_state.user_data['age']}")
            st.write(f"**Gender:** {st.session_state.user_data['gender']}")
        with col2:
            st.write(f"**Height:** {st.session_state.user_data['height_cm']} cm")
            st.write(f"**Weight:** {st.session_state.user_data['weight_kg']} kg")
            st.write(f"**BMI:** {st.session_state.user_data['bmi']:.1f}")

    # Diet preference selection
    st.markdown("### Select your preference:")
    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "🥬 Vegetarian",
            use_container_width=True,
            key="vegetarian_btn",
        ):
            st.session_state.user_data["diet_preference"] = "Vegetarian"
            st.session_state.wizard_step = 4
            st.rerun()

    with col2:
        if st.button(
            "🍗 Non-Vegetarian",
            use_container_width=True,
            key="non_vegetarian_btn",
        ):
            st.session_state.user_data["diet_preference"] = "Non-Vegetarian"
            st.session_state.wizard_step = 4
            st.rerun()

    # Navigation
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 2
            st.rerun()


def render_step_4_recommendations() -> None:
    """Step 4: Display personalized meal recommendations."""
    st.title("🍽️ Meal Recommendations")
    st.subheader("Step 4 of 5: Personalized Meals")

    # Display profile
    with st.expander("📋 Your Profile", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Name:** {st.session_state.user_data['name']}")
            st.write(f"**BMI:** {st.session_state.user_data['bmi']:.1f}")
            st.write(f"**Category:** {st.session_state.user_data['bmi_category']}")
        with col2:
            st.write(f"**Diet:** {st.session_state.user_data['diet_preference']}")
            st.write(f"**Height:** {st.session_state.user_data['height_cm']} cm")
            st.write(f"**Weight:** {st.session_state.user_data['weight_kg']} kg")

    # Load dataset and prepare preferences
    dataset = load_demo_dataset()

    # Filter by diet preference
    diet_pref = st.session_state.user_data["diet_preference"]
    filtered_dataset = dataset[dataset["diet_preference"] == diet_pref]

    if filtered_dataset.empty:
        st.warning(f"No {diet_pref} meals available in the database.")
        filtered_dataset = dataset

    # Create preferences for recommendation engine
    preferences = {
        "diet_preference": diet_pref,
        "goal": "Maintenance",
        "cuisine": "Any",
        "calories": 450,
        "protein": 25,
        "budget": 10,
    }

    # Get recommendations
    recommendations = recommend_meals(filtered_dataset, preferences, top_n=6)

    st.markdown("### Top Recommendations for You:")
    for idx, item in enumerate(recommendations, start=1):
        with st.expander(
            f"{idx}. {item['title']} — Score: {item['recommendation_score']:.1f}%",
            expanded=idx == 1,
        ):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Cuisine:** {item['cuisine']}")
                st.write(f"**Calories:** {item['calories']} kcal")
                st.write(f"**Protein:** {item['protein']}g")
            with col2:
                st.write(f"**Budget:** ${item['budget']}")
                st.write(f"**Diet:** {item['diet_preference']}")
            st.write(f"**Why:** {item['explanation']}")

    # Navigation
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 3
            st.rerun()
    with col2:
        st.empty()
    with col3:
        if st.button("Next →", use_container_width=True):
            # Save progress before moving to step 5
            save_progress_record(
                name=st.session_state.user_data["name"],
                age=st.session_state.user_data["age"],
                gender=st.session_state.user_data["gender"],
                height_cm=st.session_state.user_data["height_cm"],
                weight_kg=st.session_state.user_data["weight_kg"],
                bmi=st.session_state.user_data["bmi"],
                bmi_category=st.session_state.user_data["bmi_category"],
                diet_preference=st.session_state.user_data["diet_preference"],
            )
            st.session_state.wizard_step = 5
            st.rerun()


def render_step_5_progress() -> None:
    """Step 5: Show progress tracking and history."""
    st.title("📈 Your Progress")
    st.subheader("Step 5 of 5: Health Journey")

    # Get user's progress records
    user_name = st.session_state.user_data["name"]
    progress_df = load_progress_records(user_name)

    if progress_df.empty:
        st.info("No progress records found yet.")
    else:
        # Display latest metrics
        latest = progress_df.iloc[-1]
        st.markdown("### Latest Record")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Weight", f"{latest['weight_kg']:.1f} kg")
        with col2:
            st.metric("BMI", f"{latest['bmi']:.1f}")
        with col3:
            st.metric("BMI Category", latest["bmi_category"])
        with col4:
            st.metric("Date", latest["date"][:10])

        # Display all records
        st.markdown("### All Records")
        display_df = progress_df[["date", "weight_kg", "bmi", "bmi_category", "diet_preference"]].copy()
        display_df["date"] = pd.to_datetime(display_df["date"]).dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Progress visualization (if multiple records)
        if len(progress_df) > 1:
            st.markdown("### Progress Chart")
            progress_df["date"] = pd.to_datetime(progress_df["date"])
            
            col1, col2 = st.columns(2)
            with col1:
                st.line_chart(
                    progress_df.set_index("date")[["weight_kg"]],
                    use_container_width=True,
                )
                st.caption("Weight Trend")
            with col2:
                st.line_chart(
                    progress_df.set_index("date")[["bmi"]],
                    use_container_width=True,
                )
                st.caption("BMI Trend")

    # Navigation
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back", use_container_width=True):
            st.session_state.wizard_step = 4
            st.rerun()
    with col2:
        if st.button("📊 New Session", use_container_width=True):
            st.session_state.wizard_step = 1
            st.session_state.user_data = {
                "name": "",
                "age": 25,
                "gender": "Male",
                "height_cm": 170,
                "weight_kg": 70,
                "diet_preference": "Non-Vegetarian",
                "bmi": None,
                "bmi_category": None,
            }
            st.rerun()


# Main app flow
def main() -> None:
    """Render the appropriate step based on wizard_step."""
    if st.session_state.wizard_step == 1:
        render_step_1_profile()
    elif st.session_state.wizard_step == 2:
        render_step_2_bmi()
    elif st.session_state.wizard_step == 3:
        render_step_3_diet_preference()
    elif st.session_state.wizard_step == 4:
        render_step_4_recommendations()
    elif st.session_state.wizard_step == 5:
        render_step_5_progress()


if __name__ == "__main__":
    main()
