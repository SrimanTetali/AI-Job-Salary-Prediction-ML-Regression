import os
from datetime import date, timedelta

import joblib
import pandas as pd
import streamlit as st

# ============================================================
# Page configuration
# ============================================================
st.set_page_config(
    page_title="AI Salary Intelligence",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

# This feature list is taken from the uploaded trained pipeline.
SKILL_COLUMNS = [
    "skill_aws", "skill_azure", "skill_computer_vision",
    "skill_data_visualization", "skill_deep_learning", "skill_docker",
    "skill_gcp", "skill_git", "skill_hadoop", "skill_java",
    "skill_kubernetes", "skill_linux", "skill_mlops",
    "skill_mathematics", "skill_nlp", "skill_pytorch", "skill_python",
    "skill_r", "skill_sql", "skill_scala", "skill_spark",
    "skill_statistics", "skill_tableau", "skill_tensorflow",
]

SKILL_LABELS = {
    "skill_aws": "AWS",
    "skill_azure": "Azure",
    "skill_computer_vision": "Computer Vision",
    "skill_data_visualization": "Data Visualization",
    "skill_deep_learning": "Deep Learning",
    "skill_docker": "Docker",
    "skill_gcp": "Google Cloud (GCP)",
    "skill_git": "Git",
    "skill_hadoop": "Hadoop",
    "skill_java": "Java",
    "skill_kubernetes": "Kubernetes",
    "skill_linux": "Linux",
    "skill_mlops": "MLOps",
    "skill_mathematics": "Mathematics",
    "skill_nlp": "Natural Language Processing",
    "skill_pytorch": "PyTorch",
    "skill_python": "Python",
    "skill_r": "R",
    "skill_sql": "SQL",
    "skill_scala": "Scala",
    "skill_spark": "Apache Spark",
    "skill_statistics": "Statistics",
    "skill_tableau": "Tableau",
    "skill_tensorflow": "TensorFlow",
}

# ============================================================
# Styling
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Improve visibility of Streamlit input labels */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label,
    .stSelectbox label,
    .stTextInput label,
    .stNumberInput label,
    .stSlider label,
    .stMultiSelect label,
    .stDateInput label {
        color: #26344D !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }

    .stApp {
        background:
          radial-gradient(circle at 85% 2%, rgba(54, 112, 255, .10), transparent 26rem),
          #f5f7fb;
    }
    [data-testid="stHeader"] { background: rgba(245,247,251,.88); }
    [data-testid="stSidebar"] {
        background: #101b34;
    }
    [data-testid="stSidebar"] * { color: #eef3ff !important; }
    .hero {
        padding: 2.1rem 2.2rem;
        border-radius: 22px;
        color: white;
        background: linear-gradient(120deg, #111d3a 0%, #1d3970 58%, #315ec4 100%);
        box-shadow: 0 16px 38px rgba(26, 48, 94, .16);
        margin-bottom: 1.4rem;
    }
    .hero-kicker {
        color: #b9ccff;
        text-transform: uppercase;
        letter-spacing: .15em;
        font-size: .72rem;
        font-weight: 700;
    }
    .hero h1 {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.12;
        margin: .55rem 0 .65rem 0;
        font-weight: 800;
    }
    .hero p { color: #dbe6ff; font-size: 1rem; max-width: 760px; margin: 0; }
    .section-heading {
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.16rem;
        color: #172541;
        margin: .4rem 0 .2rem 0;
    }
    .section-sub {
        color: #6b7891;
        font-size: .88rem;
        margin-bottom: .8rem;
    }
    .panel {
        background: white;
        border: 1px solid #e6ebf3;
        border-radius: 17px;
        padding: 1.1rem 1.25rem .7rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 5px 18px rgba(27, 45, 82, .035);
    }
    .result-card {
        background: linear-gradient(135deg, #102044, #244b96);
        border-radius: 20px;
        padding: 1.5rem 1.7rem;
        color: white;
        margin-top: .7rem;
        box-shadow: 0 14px 32px rgba(24, 54, 112, .17);
    }
    .result-label {
        color: #c4d5ff;
        text-transform: uppercase;
        letter-spacing: .12em;
        font-size: .72rem;
        font-weight: 700;
    }
    .result-value {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 5vw, 3.2rem);
        font-weight: 800;
        margin: .25rem 0;
    }
    div.stButton > button, div.stFormSubmitButton > button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 3rem;
    }
    div.stFormSubmitButton > button {
        background: #2456bd;
        border: 1px solid #2456bd;
        color: white;
    }
    div.stFormSubmitButton > button:hover {
        background: #183f94;
        border-color: #183f94;
        color: white;
    }
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e6ebf3;
        padding: .8rem 1rem;
        border-radius: 14px;
    }
    /* Improve contrast in the prediction summary cards */
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] label {
        color: #52617a !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div {
        color: #172541 !important;
        opacity: 1 !important;
        font-weight: 700 !important;
    }
    /* Make the model-input expander readable */
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span {
        color: #26344D !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }
    [data-testid="stExpander"] {
        border-color: #cbd5e1 !important;
    }
    /* Improve text and table readability in the expanded review */
    [data-testid="stExpander"] [data-testid="stDataFrame"] {
        color: #26344D !important;
    }
    /* Use a dedicated notice instead of Streamlit's theme-dependent st.info */
    .prediction-notice {
        display: block !important;
        width: 100%;
        box-sizing: border-box;
        background: #EAF2FF !important;
        color: #172541 !important;
        border: 1px solid #B8CCF0;
        border-left: 5px solid #2456BD;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        font-weight: 600;
        line-height: 1.7;
        opacity: 1 !important;
    }
    .prediction-notice * {
        color: #172541 !important;
        opacity: 1 !important;
    }
    .footnote { color: #7b879b; font-size: .78rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# Model loading and compatibility checks
# ============================================================
@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


def get_pipeline_feature_names(pipeline):
    """Read expected raw input feature names from the fitted ColumnTransformer."""
    try:
        preprocessor = pipeline.named_steps["Preprocessor"]
        return list(preprocessor.feature_names_in_)
    except Exception as exc:
        raise RuntimeError(
            "The loaded file does not appear to be the expected fitted "
            "Preprocessor + Model pipeline."
        ) from exc


if not os.path.isfile(MODEL_PATH):
    st.error(
        "`model.pkl` was not found. Place the downloaded MLflow model file "
        "in the same GitHub repository folder as `app.py`."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH, os.path.getmtime(MODEL_PATH))
    expected_features = get_pipeline_feature_names(model)
except Exception as exc:
    st.error("Unable to load the model. Check the package versions in requirements.txt.")
    st.exception(exc)
    st.stop()

required_features = {
    "job_title", "experience_level", "employment_type", "company_location",
    "company_size", "employee_residence", "remote_ratio", "education_required",
    "years_experience", "industry", "job_description_length", "benefits_score",
    "company_name", "posting_month", "days_to_deadline", "total_skills",
    "experience_squared", "skills_per_experience",
}
missing_schema = sorted(required_features.difference(expected_features))
if missing_schema:
    st.error("The model's input schema differs from the app's supported schema.")
    st.write("Missing expected features:", missing_schema)
    st.stop()

# ============================================================
# Sidebar
# ============================================================
with st.sidebar:
    st.markdown("## 💼 Salary Intelligence")
    st.markdown("---")
    st.markdown("### About this tool")
    st.write(
        "An AI-powered salary estimation tool that uses job, experience, "
        "skill and company attributes to estimate annual compensation."
    )
    st.markdown("---")
    st.markdown("**Model**")
    st.write("Gradient Boosting Regressor")
    st.markdown("**Prediction target**")
    st.write("Annual salary (USD)")
    st.markdown("**Model pipeline**")
    st.write("Preprocessing + regression")
    st.markdown("---")
    st.caption("Machine Learning Regression Project")

# ============================================================
# Hero
# ============================================================
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Recruitment analytics · Machine learning</div>
      <h1>Understand the value<br>of every opportunity.</h1>
      <p>Estimate an annual job salary using role requirements, experience,
      technical skills and company information. Complete the details below
      to generate an AI-assisted salary estimate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# Input form
# ============================================================
with st.form("salary_estimator", clear_on_submit=False):
    st.markdown('<div class="section-heading">01 · Role & experience</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Describe the position and the experience level required.</div>', unsafe_allow_html=True)

    a1, a2, a3 = st.columns(3)
    with a1:
        job_title = st.text_input("Job title", value="Data Scientist", placeholder="e.g. Data Scientist")
        experience_level = st.selectbox("Experience level", ["Entry", "Mid", "Senior", "Executive"], index=1)
    with a2:
        years_experience = st.number_input("Years of experience", min_value=0.0, max_value=60.0, value=3.0, step=1.0)
        education_required = st.selectbox("Education required", ["Associate", "Bachelor", "Master", "PhD"], index=2)
    with a3:
        employment_type = st.selectbox("Employment type", ["Full-time", "Part-time", "Contract", "Freelance"])
        remote_ratio = st.select_slider("Remote work ratio", options=[0, 50, 100], value=50, format_func=lambda x: f"{x}%")

    st.markdown("---")
    st.markdown('<div class="section-heading">02 · Company & location</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Add company information and the employee work location.</div>', unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    with b1:
        company_name = st.text_input("Company name", value="Example Company")
        company_size = st.selectbox("Company size", ["Small", "Medium", "Large"], index=1)
    with b2:
        company_location = st.text_input("Company location", value="United States")
        employee_residence = st.text_input("Employee residence", value="United States")
    with b3:
        industry = st.text_input("Industry", value="Technology")
        benefits_score = st.slider("Benefits score", min_value=0.0, max_value=10.0, value=5.0, step=0.5)

    st.markdown("---")
    st.markdown('<div class="section-heading">03 · Skills & job details</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Choose the skills required by the job and provide posting details.</div>', unsafe_allow_html=True)

    skill_labels = [SKILL_LABELS[c] for c in SKILL_COLUMNS]
    selected_skill_labels = st.multiselect(
        "Required skills",
        options=skill_labels,
        default=["Python", "SQL", "Statistics"] if all(x in skill_labels for x in ["Python", "SQL", "Statistics"]) else [],
        help="Select all skills listed in the job description. The model was trained on these 24 skill indicators.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        job_description_length = st.number_input(
            "Job description length (characters)",
            min_value=0, max_value=100000, value=1800, step=100
        )
    with c2:
        posting_date = st.date_input("Posting date", value=date.today())
    with c3:
        application_deadline = st.date_input(
            "Application deadline", value=date.today() + timedelta(days=30)
        )

    submitted = st.form_submit_button("✦  Estimate annual salary", use_container_width=True)

# ============================================================
# Prediction
# ============================================================
if submitted:
    validation_errors = []
    if not job_title.strip():
        validation_errors.append("Enter a job title.")
    if not company_name.strip():
        validation_errors.append("Enter a company name.")
    if not company_location.strip() or not employee_residence.strip():
        validation_errors.append("Enter both company location and employee residence.")
    if not industry.strip():
        validation_errors.append("Enter an industry.")
    if application_deadline < posting_date:
        validation_errors.append("Application deadline cannot be earlier than posting date.")

    if validation_errors:
        for error in validation_errors:
            st.error(error)
    else:
        selected_skill_columns = {
            column for column, label in SKILL_LABELS.items()
            if label in selected_skill_labels
        }
        total_skills = len(selected_skill_columns)

        raw_row = {
            "job_title": job_title.strip(),
            "experience_level": experience_level,
            "employment_type": employment_type,
            "company_location": company_location.strip(),
            "company_size": company_size,
            "employee_residence": employee_residence.strip(),
            "remote_ratio": int(remote_ratio),
            "education_required": education_required,
            "years_experience": float(years_experience),
            "industry": industry.strip(),
            "job_description_length": int(job_description_length),
            "benefits_score": float(benefits_score),
            "company_name": company_name.strip(),
            "posting_month": int(posting_date.month),
            "days_to_deadline": int((application_deadline - posting_date).days),
            "total_skills": total_skills,
            "experience_squared": float(years_experience) ** 2,
            "skills_per_experience": total_skills / (float(years_experience) + 1.0),
        }
        for skill_column in SKILL_COLUMNS:
            raw_row[skill_column] = int(skill_column in selected_skill_columns)

        # Keep precisely the feature names and order expected by the trained model.
        absent = [feature for feature in expected_features if feature not in raw_row]
        if absent:
            st.error("The app could not build all model inputs: " + ", ".join(absent))
        else:
            input_frame = pd.DataFrame(
                [{feature: raw_row[feature] for feature in expected_features}]
            )
            try:
                prediction = float(model.predict(input_frame)[0])
                if not pd.notna(prediction):
                    raise ValueError("The model returned a non-numeric prediction.")

                st.markdown(
                    f"""
                    <div class="result-card">
                      <div class="result-label">Estimated annual salary</div>
                      <div class="result-value">${prediction:,.0f}</div>
                      <div style="color:#d7e3ff;font-size:.92rem">
                        USD · Model-generated estimate
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Experience", f"{years_experience:g} years")
                m2.metric("Skills selected", f"{total_skills}")
                m3.metric("Work arrangement", f"{remote_ratio}% remote")

                with st.expander("Review the values sent to the model"):
                    st.dataframe(input_frame, use_container_width=True, hide_index=True)

                st.markdown(
                    """
                    <div class="prediction-notice">
                        This estimate reflects patterns learned from the training dataset.
                        It is an informational prediction, not a guaranteed offer or a
                        live market salary quotation.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error("Prediction failed. Verify that the model and dependency versions match.")
                st.exception(exc)

st.markdown("---")
st.markdown(
    '<div class="footnote">AI Job Salary Prediction · Built with Streamlit and a trained Gradient Boosting pipeline. '
    'Salary estimates are for informational purposes only.</div>',
    unsafe_allow_html=True,
)
