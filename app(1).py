from sklearn.model_selection import train_test_split

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Machine Learning-Based Prediction of Diabetes",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# LOAD PROJECT FILES
BASE_DIR = Path(__file__).parent

MODEL_PATH = BASE_DIR / "diabetes_random_forest.pkl"
DATA_PATH = BASE_DIR / "diabetes_prediction_dataset.csv"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df = load_data()

# SIDEBAR NAVIGATION
st.sidebar.title("🩺 DIABETES RISK")
st.sidebar.caption("INTELLIGENCE DASHBOARD")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Overview",
        "AI Risk Assessment",
        "Population Analytics",
        "Model Performance",
        "About the Project"
    ]
)


# ----------------------------------
# DASHBOARD STYLING
# ----------------------------------

st.markdown("""
<style>

.main {
    background-color: #F5F8FC;
}

[data-testid="stSidebar"] {
    background-color: #102A43;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3 {
    color: #102A43;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E1E8F0;
    box-shadow: 0 3px 10px rgba(0,0,0,0.04);
}

.stButton button {
    background-color: #087E8B;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton button:hover {
    background-color: #05636D;
    color: white;
}

</style>
""", unsafe_allow_html=True)



# ----------------------------------
# EXECUTIVE OVERVIEW
# ----------------------------------

if page == "Executive Overview":

    st.title("Machine Learning-Based Prediction of Diabetes")
    st.subheader("AI-Powered Diabetes Prediction and Population Insights")

    st.markdown("""
    Welcome to the Diabetes Risk Intelligence Dashboard.

    This platform uses a trained Random Forest machine learning
    model to estimate diabetes status from selected health
    and lifestyle indicators.
    """)

    total_records = len(df)
    diabetes_cases = int(df["diabetes"].sum())
    non_diabetes = total_records - diabetes_cases
    prevalence = (diabetes_cases / total_records) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records:,}")
    col2.metric("Diabetes Cases", f"{diabetes_cases:,}")
    col3.metric("No Diabetes", f"{non_diabetes:,}")
    col4.metric("Diabetes Prevalence", f"{prevalence:.2f}%")

    st.divider()

    st.subheader("Project Workflow")

    st.markdown("""
    1. Data collection and exploration
    2. Data cleaning and preprocessing
    3. Feature engineering and selection
    4. Random Forest model development
    5. Model evaluation
    6. Interactive dashboard deployment
    """)

    st.info(
        "The dashboard supports preliminary risk assessment "
        "and is not a substitute for medical diagnosis."
    )



# ----------------------------------
# AI RISK ASSESSMENT
# ----------------------------------

elif page == "AI Risk Assessment":

    st.title("AI Diabetes Risk Assessment")

    st.write(
        "Enter the individual's health and lifestyle information "
        "to generate a machine learning prediction."
    )

    with st.form("diabetes_assessment_form"):

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                sorted(df["gender"].dropna().unique())
            )

            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=35
            )

            hypertension = st.selectbox(
                "Hypertension",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

            heart_disease = st.selectbox(
                "Heart Disease",
                [0, 1],
                format_func=lambda x: "Yes" if x == 1 else "No"
            )

        with col2:

            smoking_history = st.selectbox(
                "Smoking History",
                sorted(df["smoking_history"].dropna().unique())
            )

            bmi = st.number_input(
                "BMI",
                min_value=10.0,
                max_value=100.0,
                value=25.0
            )

            hba1c = st.number_input(
                "HbA1c Level",
                min_value=3.0,
                max_value=20.0,
                value=5.5
            )

            glucose = st.number_input(
                "Blood Glucose Level",
                min_value=50,
                max_value=500,
                value=100
            )

        submitted = st.form_submit_button(
            "Generate Diabetes Prediction",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "gender": gender,
            "age": age,
            "hypertension": hypertension,
            "heart_disease": heart_disease,
            "smoking_history": smoking_history,
            "bmi": bmi,
            "HbA1c_level": hba1c,
            "blood_glucose_level": glucose
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        diabetes_probability = probabilities[
            list(model.classes_).index(1)
        ]

        st.divider()

        st.subheader("Prediction Results")

        if prediction == 1:

            st.error("Model Prediction: Diabetes")

        else:

            st.success("Model Prediction: No Diabetes")

        col1, col2 = st.columns(2)

        col1.metric(
            "Diabetes Probability",
            f"{diabetes_probability:.2%}"
        )

        col2.metric(
            "No Diabetes Probability",
            f"{probabilities[list(model.classes_).index(0)]:.2%}"
        )

        st.progress(float(diabetes_probability))

        st.caption(
            "These are model-estimated probabilities, not "
            "clinically calibrated risk percentages or a diagnosis."
        )

        st.warning(
            "This prediction is for educational and decision-support "
            "purposes only. Consult a qualified healthcare professional "
            "for medical assessment."
        )



# ----------------------------------
# POPULATION ANALYTICS
# ----------------------------------

elif page == "Population Analytics":

    st.title("Population Analytics")
    st.write(
        "Explore diabetes distribution and health indicator patterns "
        "across the dataset."
    )

    # KPI METRICS
    total = len(df)
    diabetes_cases = int(df["diabetes"].sum())
    non_diabetes = total - diabetes_cases
    prevalence = (diabetes_cases / total) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Population", f"{total:,}")
    col2.metric("Diabetes Cases", f"{diabetes_cases:,}")
    col3.metric("No Diabetes", f"{non_diabetes:,}")
    col4.metric("Prevalence", f"{prevalence:.2f}%")

    st.divider()

    # DIABETES DISTRIBUTION
    st.subheader("Diabetes Distribution")

    distribution = df["diabetes"].value_counts().reset_index()
    distribution.columns = ["Diabetes Status", "Count"]

    distribution["Diabetes Status"] = distribution[
        "Diabetes Status"
    ].map({
        0: "No Diabetes",
        1: "Diabetes"
    })

    fig_pie = px.pie(
        distribution,
        names="Diabetes Status",
        values="Count",
        hole=0.45,
        title="Population Diabetes Distribution"
    )

    st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()

    # AGE DISTRIBUTION
    st.subheader("Age Distribution by Diabetes Status")

    age_data = df.copy()

    age_data["Diabetes Status"] = age_data["diabetes"].map({
        0: "No Diabetes",
        1: "Diabetes"
    })

    fig_age = px.histogram(
        age_data,
        x="age",
        color="Diabetes Status",
        nbins=30,
        barmode="overlay",
        opacity=0.7,
        title="Age Distribution"
    )

    st.plotly_chart(fig_age, use_container_width=True)

    st.divider()

    # GENDER ANALYSIS
    st.subheader("Diabetes Distribution by Gender")

    gender_data = (
        df.groupby(["gender", "diabetes"])
        .size()
        .reset_index(name="Count")
    )

    gender_data["Diabetes Status"] = gender_data["diabetes"].map({
        0: "No Diabetes",
        1: "Diabetes"
    })

    fig_gender = px.bar(
        gender_data,
        x="gender",
        y="Count",
        color="Diabetes Status",
        barmode="group",
        title="Diabetes Cases Across Gender Groups"
    )

    st.plotly_chart(fig_gender, use_container_width=True)

    st.divider()

    # HEALTH INDICATOR ANALYSIS
    st.subheader("Health Indicator Analysis")

    indicator = st.selectbox(
        "Select Health Indicator",
        ["bmi", "HbA1c_level", "blood_glucose_level"]
    )

    fig_health = px.box(
        age_data,
        x="Diabetes Status",
        y=indicator,
        color="Diabetes Status",
        title=f"{indicator} Distribution by Diabetes Status"
    )

    st.plotly_chart(fig_health, use_container_width=True)



# ----------------------------------
# MODEL PERFORMANCE
# ----------------------------------

elif page == "Model Performance":

    st.title("Model Performance")
    st.write(
        "Evaluation of the trained Random Forest model "
        "using unseen test data."
    )

    # RECONSTRUCT TEST DATA

    df_clean = df.copy()

    df_clean = df_clean.drop_duplicates()

    df_clean["gender"] = (
        df_clean["gender"].str.strip().str.lower()
    )

    df_clean["smoking_history"] = (
        df_clean["smoking_history"].str.strip().str.lower()
    )

    features = [
        "gender",
        "age",
        "hypertension",
        "heart_disease",
        "smoking_history",
        "bmi",
        "HbA1c_level",
        "blood_glucose_level"
    ]

    X = df_clean[features]
    y = df_clean["diabetes"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # MODEL EVALUATION

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_pred_proba)

    # PERFORMANCE METRICS

    st.subheader("Model Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("Balanced Accuracy", f"{balanced_accuracy:.2%}")
    col3.metric("ROC-AUC", f"{auc:.3f}")

    col4, col5, col6 = st.columns(3)

    col4.metric("Precision", f"{precision:.2%}")
    col5.metric("Recall", f"{recall:.2%}")
    col6.metric("F1 Score", f"{f1:.3f}")

    st.divider()

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["No Diabetes", "Diabetes"],
        y=["No Diabetes", "Diabetes"],
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Cases"
        },
        color_continuous_scale="Blues"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()

    # ROC CURVE

    st.subheader("ROC Curve")

    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

    fig_roc = go.Figure()

    fig_roc.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode="lines",
        name="Random Forest"
    ))

    fig_roc.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Random Classifier",
        line=dict(dash="dash")
    ))

    fig_roc.update_layout(
        title=f"ROC-AUC: {auc:.3f}",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=450
    )

    st.plotly_chart(fig_roc, use_container_width=True)

    st.divider()

    # CLASSIFICATION REPORT

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes", "Diabetes"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )



# ----------------------------------
# ABOUT THE PROJECT
# ----------------------------------

elif page == "About the Project":

    st.title("About the Project")
    st.subheader("Diabetes Risk Intelligence Dashboard")

    st.markdown("""
    This project explores the application of Machine Learning
    in diabetes prediction using selected health and
    lifestyle indicators.

    The system uses a trained Random Forest model to
    classify individuals into two categories:
    No Diabetes and Diabetes.
    """)

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Develop a machine learning model for diabetes prediction.
    - Identify relevant health and lifestyle indicators.
    - Evaluate model performance using classification metrics.
    - Develop an interactive dashboard for risk assessment.
    - Present population-level patterns through visual analytics.
    """)

    st.divider()

    st.subheader("Methodology")

    st.markdown("""
    1. Dataset collection
    2. Exploratory data analysis
    3. Data cleaning and preprocessing
    4. Feature selection and model development
    5. Model evaluation and comparison
    6. Dashboard development and deployment
    """)

    st.divider()

    st.subheader("Technology Stack")

    col1, col2, col3 = st.columns(3)

    col1.markdown("**Programming**")
    col1.write("Python, Pandas, NumPy")

    col2.markdown("**Machine Learning**")
    col2.write("Scikit-learn, Random Forest")

    col3.markdown("**Visualization**")
    col3.write("Streamlit, Plotly")

    st.divider()

    st.subheader("Prediction Classes")

    st.write("0 — No Diabetes")
    st.write("1 — Diabetes")

    st.info(
        "This dashboard is an educational decision-support "
        "prototype. Predictions are not medical diagnoses. "
        "Consult qualified healthcare professionals for "
        "medical assessment."
    )

