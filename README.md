# NutriAI

NutriAI is a modular machine learning and Streamlit-based nutrition recommendation project designed to help users discover meals that align with their health goals, dietary preferences, budget, and cuisine interests.

## Project Overview

NutriAI combines data preprocessing, exploratory data analysis, recommendation logic, and a simple dashboard interface to create an end-to-end smart nutrition assistant. The project is built as a clean Python ML workflow with reusable modules, making it suitable for academic projects, prototypes, and extension into production-ready recommendation systems.

## Problem Statement

Traditional meal planning often requires manually comparing calories, protein intake, budget constraints, and personal preferences. This process can be time-consuming and inconsistent. NutriAI addresses this by automating meal discovery using structured data and machine learning techniques, making personalized nutrition recommendations more accessible and efficient.

## Objectives

- Build a modular and maintainable Python ML project structure.
- Provide nutrition-focused recommendation logic based on user preferences.
- Enable exploratory analysis and dashboard-style visual reporting.
- Support model training and inference for categorization and recommendation workflows.
- Deliver a polished user experience through a Streamlit frontend.

## ML Workflow

The project follows a simple end-to-end machine learning pipeline:

1. Load and inspect the dataset.
2. Clean and preprocess nutritional data.
3. Perform exploratory data analysis to understand feature distributions.
4. Build recommendation features using text-based similarity.
5. Train and evaluate lightweight machine learning models.
6. Save the best model for reuse in prediction workflows.
7. Serve the result through the Streamlit application.

## Technologies Used

- Python 3.12
- Streamlit
- pandas
- NumPy
- scikit-learn
- Plotly
- Joblib
- Pytest

## Folder Structure

```text
nutri/
├── app.py                     # Streamlit application entry point
├── requirements.txt          # Project dependencies
├── src/
│   ├── data/
│   │   ├── dataset.py         # Dataset inspection/loading helpers
│   │   └── preprocess.py      # Cleaning and feature engineering logic
│   ├── models/
│   │   ├── recommend.py       # Content-based recommendation engine
│   │   ├── train_model.py     # Model training and evaluation
│   │   └── predict.py          # Prediction wrapper
│   └── utils/
│       ├── eda.py             # Exploratory visualizations
│       ├── dashboard.py       # Dashboard chart helpers
│       ├── nutrition.py       # Nutrition planning utilities
│       └── utils.py           # Shared data/model helpers
├── tests/
│   └── test_core.py           # Core regression and behavior tests
└── data/                      # Dataset and supporting assets
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/shreekhand99/nutri.git
cd nutri
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Start the Streamlit demo application:

```bash
streamlit run app.py
```

To run the test suite:

```bash
pytest
```

To format the codebase with Black:

```bash
black app.py src/data/*.py src/models/*.py src/utils/*.py tests/test_core.py
```

## Screenshots Placeholder

Add screenshots here to showcase:

- User profile page
- Meal recommendation results
- Nutrition dashboard visualizations

Example placeholder:

```text
![NutriAI Dashboard](docs/screenshots/dashboard.png)
```

## Future Scope

- Integrate with a real-world recipe or food dataset.
- Add user authentication and personalized saved profiles.
- Expand the recommendation engine with collaborative filtering.
- Improve model generalization and deployment readiness.
- Add API endpoints and deployment support for cloud hosting.

## License

This project is licensed under the MIT License. See the LICENSE file for details.
