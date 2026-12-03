
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Diabetes AI | Health Intelligence",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. LOAD EXISTING MODEL
# ==========================================

MODEL_PATH = Path(__file__).parent / "diabetes_random_forest.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F4F8FC;
    color: #19324D;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E1EAF2;
}

[data-testid="stSidebar"] * {
    color: #19324D;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #153D65;
    margin-bottom: 4px;
}

.subtitle {
    color: #71849A;
    font-size: 15px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    border: 1px solid #E1EAF2;
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 3px 12px rgba(30, 70, 110, 0.04);
}

.metric-label {
    color: #71849A;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #087FA5;
    font-size: 27px;
    font-weight: 800;
    margin-top: 7px;
}

.section-title {
    color: #153D65;
    font-size: 21px;
    font-weight: 750;
}

div.stButton > button {
    background-color: #087FA5;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 22px;
}

div.stButton > button:hover {
    background-color: #056582;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("## 🩺 DIABETES AI")

    st.caption("HEALTH INTELLIGENCE PLATFORM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Executive Overview",
            "AI Risk Assessment",
            "Population Analytics",
            "Model Performance",
            "Explainable AI",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    if model_loaded:
        st.success("Prediction model loaded")
    else:
        st.error("Model unavailable")

    st.caption("Machine Learning Based Diabetes Prediction")

    st.caption("Academic Project | 2026")

# ==========================================
# 5. FEATURE INFORMATION
# ==========================================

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

# ==========================================
# 6. EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    st.markdown(
        '<div class="main-title">Diabetes Risk Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Machine learning-based prediction using patient '
        'demographic and clinical data.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "An intelligent analytical platform designed to "
        "demonstrate how machine learning can support "
        "diabetes risk identification."
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("MODEL TYPE", "Random Forest"),
        ("INPUT FEATURES", "08"),
        ("PREDICTION CLASSES", "02"),
        ("SYSTEM STATUS", "Active" if model_loaded else "Offline")
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.write("")

    # TWO-COLUMN SECTION

    left, right = st.columns([1.15, 1])

    with left:

        st.markdown(
            '<div class="section-title">Project Objectives</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        - Apply machine learning to diabetes prediction.
        - Analyse demographic and clinical indicators.
        - Evaluate predictive model performance.
        - Demonstrate an interactive risk assessment system.
        - Support research into early risk identification.
        """)

    with right:

        st.markdown(
            '<div class="section-title">Model Input Composition</div>',
            unsafe_allow_html=True
        )

        composition = pd.DataFrame({
            "Feature type": [
                "Numerical",
                "Binary",
                "Categorical"
            ],
            "Number of features": [4, 2, 2]
        })

        fig = px.pie(
            composition,
            names="Feature type",
            values="Number of features",
            hole=0.58,
            color_discrete_sequence=[
                "#087FA5",
                "#24B89A",
                "#8A72E8"
            ]
        )

        fig.update_layout(
            height=280,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend_title_text=""
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.markdown(
        '<div class="section-title">Prediction Capabilities</div>',
        unsafe_allow_html=True
    )

    st.info(
        "The trained model performs binary classification: "
        "Class 0 represents No Diabetes and Class 1 represents Diabetes."
    )

# ==========================================
# 7. OTHER DASHBOARD SECTIONS
# ==========================================

elif page == "AI Risk Assessment":

    st.title("AI Risk Assessment")

    st.write(
        "This section will allow users to enter patient "
        "demographic and clinical information and obtain "
        "a prediction from the trained model."
    )

    st.info("Patient assessment functionality is being developed in Stage 3.")

elif page == "Population Analytics":

    st.title("Population Health Analytics")

    st.info(
        "Interactive dataset exploration, demographic "
        "comparisons and diabetes distribution will be "
        "implemented in the next development stage."
    )

elif page == "Model Performance":

    st.title("Model Performance Centre")

    st.info(
        "Confusion matrix, ROC curve, precision, recall "
        "and F1-score visualisations will be added here."
    )

elif page == "Explainable AI":

    st.title("Explainable Artificial Intelligence")

    st.info(
        "Feature importance and prediction explanations "
        "will be developed in a later stage."
    )

elif page == "About Project":

    st.title("About the Project")

    st.subheader(
        "Machine learning Based Prediction For Diabetes "
        "Using Patient Demographic and Clinical Data"
    )

    st.write("""
    This academic project explores the application of
    machine learning techniques to diabetes prediction
    using demographic and clinical indicators.

    The project uses a trained Random Forest classification
    pipeline with eight input features and two output classes.
    """)

    st.markdown("### Technologies")

    st.write("""
    - Python
    - Scikit-learn
    - Pandas
    - Streamlit
    - Plotly
    """)

    st.markdown("### Model Features")

    st.write(", ".join(features))
