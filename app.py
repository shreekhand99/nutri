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
    """Step 1: Collect user profile information with validation."""
    st.title("👋 Welcome to NutriAI")
    st.subheader("Step 1 of 5: Your Profile")
    st.write("Let's start by learning about you.")

    with st.form("profile_form"):
        # Name input with validation
        name = st.text_input(
            "Your Name *",
            value=st.session_state.user_data["name"],
            placeholder="e.g., John Doe",
        )

        col1, col2 = st.columns(2)
        
        # Age input with validation
        with col1:
            age = st.number_input(
                "Age (years) *",
                min_value=1,
                max_value=150,
                value=st.session_state.user_data["age"],
                step=1,
            )
        
        # Gender selection
        with col2:
            gender = st.selectbox(
                "Gender *",
                ["Male", "Female"],
                index=0 if st.session_state.user_data["gender"] == "Male" else 1,
            )

        # Height input with validation
        height_cm = st.number_input(
            "Height (cm) *",
            min_value=50,
            max_value=300,
            value=st.session_state.user_data["height_cm"],
            step=1,
        )

        # Weight input with validation
        weight_kg = st.number_input(
            "Weight (kg) *",
            min_value=5,
            max_value=500,
            value=st.session_state.user_data["weight_kg"],
            step=0.1,
        )

        # Submit button
        submitted = st.form_submit_button("Next →", use_container_width=True)

        if submitted:
            # Validation
            errors = []
            
            if not name or name.strip() == "":
                errors.append("Name cannot be empty.")
            if age < 1 or age > 150:
                errors.append("Age must be a reasonable positive value (1-150).")
            if height_cm <= 0:
                errors.append("Height must be positive.")
            if weight_kg <= 0:
                errors.append("Weight must be positive.")
            if not gender:
                errors.append("Gender must be selected.")

            if errors:
                # Display all validation errors
                for error in errors:
                    st.error(error)
            else:
                # All validation passed - save to session state
                st.session_state.user_data["name"] = name
                st.session_state.user_data["age"] = age
                st.session_state.user_data["gender"] = gender
                st.session_state.user_data["height_cm"] = height_cm
                st.session_state.user_data["weight_kg"] = weight_kg
                
                # Move to step 2
                st.session_state.wizard_step = 2
                st.success("Profile saved! Moving to Step 2...")
                st.rerun()


def get_bmi_category_step2(bmi: float) -> str:
    """Determine BMI category based on BMI value.
    
    Args:
        bmi: BMI value as a float.
    
    Returns:
        BMI category as string.
    """
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal Weight"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"


def render_step_2_bmi() -> None:
    """Step 2: Calculate and display BMI with category."""
    st.title("📊 Your Health Metrics")
    st.subheader("Step 2 of 5: BMI Analysis")
    
    # Get height and weight from session state
    height_cm = st.session_state.user_data["height_cm"]
    weight_kg = st.session_state.user_data["weight_kg"]
    
    # Calculate BMI using existing function from nutrition module
    bmi = calculate_bmi(weight_kg, height_cm)
    
    # Determine BMI category
    bmi_category = get_bmi_category_step2(bmi)
    
    # Store in session state
    st.session_state.user_data["bmi"] = bmi
    st.session_state.user_data["bmi_category"] = bmi_category
    
    # Display BMI value and category
    st.markdown("### Your BMI Results")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("BMI", f"{bmi:.1f}")
    with col2:
        st.metric("Category", bmi_category)
    
    # Display category information
    st.markdown(f"### {bmi_category}")
    
    # Category-specific guidance
    if bmi_category == "Underweight":
        st.info("You are underweight. Consider consulting a healthcare professional about healthy weight gain.")
    elif bmi_category == "Normal Weight":
        st.success("You have a healthy weight. Keep up your healthy lifestyle!")
    elif bmi_category == "Overweight":
        st.warning("You are overweight. Consider focusing on balanced nutrition and exercise.")
    else:  # Obese
        st.warning("You are in the obese category. Consult a healthcare professional for personalized guidance.")
    
    # Display BMI category reference table
    st.markdown("### BMI Category Reference")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.write("**Underweight**\nBMI < 18.5")
    with col2:
        st.write("**Normal Weight**\n18.5 ≤ BMI < 25")
    with col3:
        st.write("**Overweight**\n25 ≤ BMI < 30")
    with col4:
        st.write("**Obese**\nBMI ≥ 30")
    
    # Display saved profile data
    st.markdown("### Your Profile")
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Name:** {st.session_state.user_data['name']}")
        st.write(f"**Age:** {st.session_state.user_data['age']}")
        st.write(f"**Gender:** {st.session_state.user_data['gender']}")
    with col2:
        st.write(f"**Height:** {st.session_state.user_data['height_cm']} cm")
        st.write(f"**Weight:** {st.session_state.user_data['weight_kg']} kg")
    
    # Navigation buttons
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back to Step 1", use_container_width=True):
            st.session_state.wizard_step = 1
            st.rerun()
    with col2:
        st.empty()
    with col3:
        if st.button("Continue to Step 3 →", use_container_width=True):
            st.session_state.wizard_step = 3
            st.rerun()


def render_step_3_diet_preference() -> None:
    """Step 3: Select dietary preference."""
    st.title("🥗 Food Preferences")
    st.subheader("Step 3 of 5: What Type of Food Do You Prefer?")
    
    # Display profile summary for context
    with st.expander("📋 Your Profile Summary", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Name:** {st.session_state.user_data['name']}")
            st.write(f"**Age:** {st.session_state.user_data['age']}")
            st.write(f"**Gender:** {st.session_state.user_data['gender']}")
        with col2:
            st.write(f"**Height:** {st.session_state.user_data['height_cm']} cm")
            st.write(f"**Weight:** {st.session_state.user_data['weight_kg']} kg")
            st.write(f"**BMI:** {st.session_state.user_data['bmi']:.1f} ({st.session_state.user_data['bmi_category']})")
    
    # Food preference selection
    st.markdown("### Select Your Preference:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button(
            "🥬 Vegetarian",
            use_container_width=True,
            key="vegetarian_btn",
            help="Choose meals without meat, poultry, or fish"
        ):
            st.session_state.user_data["diet_preference"] = "Vegetarian"
            st.success("Vegetarian preference selected!")
            st.session_state.diet_selected = True
    
    with col2:
        if st.button(
            "🍗 Non-Vegetarian",
            use_container_width=True,
            key="non_vegetarian_btn",
            help="Choose meals including meat, poultry, or fish"
        ):
            st.session_state.user_data["diet_preference"] = "Non-Vegetarian"
            st.success("Non-Vegetarian preference selected!")
            st.session_state.diet_selected = True
    
    # Display selected preference and show Get Recommendations button
    if st.session_state.user_data["diet_preference"]:
        st.markdown("---")
        st.write(f"**Selected Preference:** {st.session_state.user_data['diet_preference']}")
        
        # Navigation buttons
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("← Back to Step 2", use_container_width=True):
                st.session_state.wizard_step = 2
                st.rerun()
        with col2:
            st.empty()
        with col3:
            if st.button("Get Recommendations →", use_container_width=True):
                st.session_state.wizard_step = 4
                st.rerun()


def render_step_4_recommendations() -> None:
    """Step 4: Display personalized meal recommendations."""
    st.title("🍽️ Meal Recommendations")
    st.subheader("Step 4 of 5: Personalized Meals for You")
    
    # Display user profile for context
    with st.expander("📋 Your Profile", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Name:** {st.session_state.user_data['name']}")
            st.write(f"**Age:** {st.session_state.user_data['age']}")
            st.write(f"**Gender:** {st.session_state.user_data['gender']}")
        with col2:
            st.write(f"**Height:** {st.session_state.user_data['height_cm']} cm")
            st.write(f"**Weight:** {st.session_state.user_data['weight_kg']} kg")
            st.write(f"**BMI:** {st.session_state.user_data['bmi']:.1f} ({st.session_state.user_data['bmi_category']})")
            st.write(f"**Diet Preference:** {st.session_state.user_data['diet_preference']}")
    
    # Load demo dataset
    dataset = load_demo_dataset()
    
    # Build user preferences for recommendation engine
    # Using user data to create preferences
    preferences = {
        "diet_preference": st.session_state.user_data["diet_preference"],
        "goal": "maintenance",
        "cuisine": "Any",
        "calories": 450,  # Base recommendation
        "protein": st.session_state.user_data["weight_kg"] * 1.8,  # Protein based on weight
        "budget": 10,
    }
    
    # Get recommendations using existing recommend_meals function
    recommendations = recommend_meals(dataset, preferences, top_n=6)
    
    # Display recommendations
    st.markdown("### Recommended Meals for You:")
    
    if not recommendations:
        st.info("No meals available matching your preferences.")
    else:
        for idx, rec in enumerate(recommendations, start=1):
            # Create a nice container for each recommendation
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Recommendation header with score
                st.markdown(
                    f"**{idx}. {rec['title']}** — Match: {rec['recommendation_score']:.0f}%"
                )
                
                # Nutritional information
                col_a, col_b, col_c, col_d = st.columns(4)
                with col_a:
                    st.metric("Calories", f"{rec['calories']} kcal")
                with col_b:
                    st.metric("Protein", f"{rec['protein']}g")
                with col_c:
                    st.metric("Cuisine", rec["cuisine"])
                with col_d:
                    st.metric("Budget", f"${rec['budget']}")
                
                # Diet preference and explanation
                st.write(f"**Diet Type:** {rec['diet_preference']}")
                st.caption(f"*{rec['explanation']}*")
                
            with col2:
                # Checkmark or selection option
                if st.checkbox(f"Select #{idx}", key=f"rec_{idx}"):
                    st.success("✓ Meal selected!")
            
            st.markdown("---")
    
    # Navigation buttons
    st.markdown("### Action")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("← Back to Step 3", use_container_width=True):
            st.session_state.wizard_step = 3
            st.rerun()
    with col2:
        st.empty()
    with col3:
        if st.button("Save Progress & Continue →", use_container_width=True):
            # Move to step 5
            st.session_state.wizard_step = 5
            st.rerun()


def render_step_5_placeholder() -> None:
    """Placeholder for Step 5 (coming soon)."""
    st.title("📈 Step 5: Coming Soon")
    st.info("Step 5 will show your progress tracking and health journey.")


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
        render_step_5_placeholder()


if __name__ == "__main__":
    main()
