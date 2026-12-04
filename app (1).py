import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #eef4ff 0%, #f8fbff 55%, #edf7f5 100%);
    }
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1150px;
    }
    .hero {
        padding: 28px 32px;
        border-radius: 18px;
        background: linear-gradient(110deg, #142d4e, #176b87);
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 8px 24px rgba(20, 45, 78, 0.16);
    }
    .hero h1 { color: white; margin: 0; font-size: 2.1rem; }
    .hero p { color: #e4f3ff; margin: 8px 0 0 0; }
    div[data-testid="stForm"] {
        background: white;
        padding: 22px;
        border: 1px solid #e2eaf3;
        border-radius: 16px;
    }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
        background: #176b87;
        color: white;
        border: 0;
        border-radius: 10px;
        padding: 0.65rem 1.3rem;
        font-weight: 600;
        width: 100%;
    }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        background: #124e68;
        color: white;
    }
    .result-card {
        background: white;
        border-radius: 16px;
        padding: 22px;
        border: 1px solid #e2eaf3;
        box-shadow: 0 5px 18px rgba(30, 60, 90, 0.07);
    }
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Model files
# Keep all three .pkl files in the same folder as app.py
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "new_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

@st.cache_resource
def load_artifacts():
    artifacts = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return artifacts, scaler

st.markdown("""
<div class="hero">
    <h1>📊 Employee Attrition Predictor</h1>
    <p>Enter employee details to estimate the attrition prediction using your trained KNN model.</p>
</div>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("new_model.pkl was not found. Place it in the same folder as app.py.")
    st.stop()

if not SCALER_PATH.exists():
    st.error(
        "scaler.pkl was not found. Your uploaded new_model.pkl contains the KNN model, "
        "OneHotEncoder and LabelEncoder, but not the fitted MinMaxScaler. "
        "Export the MinMaxScaler used during training as scaler.pkl and place it beside app.py. "
        "Do not fit a new scaler on this single input."
    )
    st.stop()

try:
    artifacts, scaler = load_artifacts()
    model = artifacts["new_model"]
    ohe = artifacts["OHE"]
    label_encoder = artifacts["LE"]
except Exception as exc:
    st.error(f"Could not load the model files: {exc}")
    st.stop()

# Categorical columns in the same order used to fit OneHotEncoder
categorical_columns = [
    "businesstravel",
    "department",
    "educationfield",
    "gender",
    "jobrole",
    "maritalstatus",
    "overtime"
]

# Numeric columns in the same order as the model's feature_names_in_
numeric_columns = [
    "education",
    "environmentsatisfaction",
    "hourlyrate",
    "jobinvolvement",
    "joblevel",
    "jobsatisfaction",
    "monthlyincome",
    "monthlyrate",
    "numcompaniesworked",
    "percentsalaryhike",
    "performancerating",
    "relationshipsatisfaction",
    "stockoptionlevel",
    "totalworkingyears",
    "trainingtimeslastyear",
    "worklifebalance",
    "yearsatcompany",
    "yearsincurrentrole",
    "yearssincelastpromotion",
    "yearswithcurrmanager"
]

# Confirm that the scaler matches the expected numeric feature count.
if not hasattr(scaler, "n_features_in_") or scaler.n_features_in_ != len(numeric_columns):
    st.error(
        f"Scaler mismatch: this app expects a fitted MinMaxScaler with "
        f"{len(numeric_columns)} numeric input features, but the loaded scaler "
        f"reports {getattr(scaler, 'n_features_in_', 'unknown')}. "
        "Use the exact scaler fitted on these 20 numeric columns during model training."
    )
    st.stop()

# Use the fitted encoder categories to keep input values consistent with training.
category_options = {
    col: list(values)
    for col, values in zip(categorical_columns, ohe.categories_)
}

st.info("Complete the employee details below. The app uses your saved OneHotEncoder and MinMaxScaler.")

with st.form("employee_form"):
    st.subheader("1. Personal and job information")
    c1, c2, c3 = st.columns(3)

    with c1:
        businesstravel = st.selectbox("Business Travel", category_options["businesstravel"])
        department = st.selectbox("Department", category_options["department"])
        educationfield = st.selectbox("Education Field", category_options["educationfield"])

    with c2:
        gender = st.selectbox("Gender", category_options["gender"])
        jobrole = st.selectbox("Job Role", category_options["jobrole"])
        maritalstatus = st.selectbox("Marital Status", category_options["maritalstatus"])

    with c3:
        overtime = st.selectbox("Overtime", category_options["overtime"])
        education = st.number_input("Education", min_value=1, max_value=5, value=3, step=1)
        joblevel = st.number_input("Job Level", min_value=1, max_value=5, value=2, step=1)

    st.divider()
    st.subheader("2. Work satisfaction and experience")
    c1, c2, c3 = st.columns(3)

    with c1:
        environmentsatisfaction = st.number_input("Environment Satisfaction", 1, 4, 3)
        jobinvolvement = st.number_input("Job Involvement", 1, 4, 3)
        jobsatisfaction = st.number_input("Job Satisfaction", 1, 4, 3)
        relationshipsatisfaction = st.number_input("Relationship Satisfaction", 1, 4, 3)

    with c2:
        hourlyrate = st.number_input("Hourly Rate", min_value=0, max_value=200, value=65)
        monthlyincome = st.number_input("Monthly Income", min_value=0, max_value=100000, value=5000, step=100)
        monthlyrate = st.number_input("Monthly Rate", min_value=0, max_value=100000, value=14000, step=100)
        percentsalaryhike = st.number_input("Percent Salary Hike", min_value=0, max_value=100, value=15)

    with c3:
        numcompaniesworked = st.number_input("Number of Companies Worked", 0, 50, 2)
        performancerating = st.number_input("Performance Rating", 1, 5, 3)
        stockoptionlevel = st.number_input("Stock Option Level", 0, 3, 1)
        trainingtimeslastyear = st.number_input("Training Times Last Year", 0, 20, 3)

    st.divider()
    st.subheader("3. Career history")
    c1, c2, c3 = st.columns(3)

    with c1:
        totalworkingyears = st.number_input("Total Working Years", 0, 60, 8)
        yearsatcompany = st.number_input("Years at Company", 0, 60, 5)
        yearsincurrentrole = st.number_input("Years in Current Role", 0, 60, 3)

    with c2:
        yearssincelastpromotion = st.number_input("Years Since Last Promotion", 0, 60, 1)
        yearswithcurrmanager = st.number_input("Years with Current Manager", 0, 60, 3)

    with c3:
        worklifebalance = st.number_input("Work-Life Balance", 1, 4, 3)

    submitted = st.form_submit_button("Predict Employee Attrition")

if submitted:
    try:
        categorical_input = pd.DataFrame([{
            "businesstravel": businesstravel,
            "department": department,
            "educationfield": educationfield,
            "gender": gender,
            "jobrole": jobrole,
            "maritalstatus": maritalstatus,
            "overtime": overtime
        }], columns=categorical_columns)

        numeric_input = pd.DataFrame([{
            "education": education,
            "environmentsatisfaction": environmentsatisfaction,
            "hourlyrate": hourlyrate,
            "jobinvolvement": jobinvolvement,
            "joblevel": joblevel,
            "jobsatisfaction": jobsatisfaction,
            "monthlyincome": monthlyincome,
            "monthlyrate": monthlyrate,
            "numcompaniesworked": numcompaniesworked,
            "percentsalaryhike": percentsalaryhike,
            "performancerating": performancerating,
            "relationshipsatisfaction": relationshipsatisfaction,
            "stockoptionlevel": stockoptionlevel,
            "totalworkingyears": totalworkingyears,
            "trainingtimeslastyear": trainingtimeslastyear,
            "worklifebalance": worklifebalance,
            "yearsatcompany": yearsatcompany,
            "yearsincurrentrole": yearsincurrentrole,
            "yearssincelastpromotion": yearssincelastpromotion,
            "yearswithcurrmanager": yearswithcurrmanager
        }], columns=numeric_columns)

        # Apply the exact fitted preprocessing objects from training.
        encoded = ohe.transform(categorical_input)
        if isinstance(encoded, pd.DataFrame):
            encoded_df = encoded.copy()
            encoded_df.columns = ohe.get_feature_names_out(categorical_columns)
        else:
            encoded_df = pd.DataFrame(
                encoded,
                columns=ohe.get_feature_names_out(categorical_columns)
            )

        scaled_values = scaler.transform(numeric_input)
        scaled_df = pd.DataFrame(scaled_values, columns=numeric_columns)

        # Match the exact feature order expected by the fitted KNN model.
        final_input = pd.concat([encoded_df, scaled_df], axis=1)
        final_input = final_input.reindex(columns=model.feature_names_in_, fill_value=0)

        prediction = model.predict(final_input)[0]
        predicted_label = label_encoder.inverse_transform([prediction])[0]

        st.markdown('<div class="result-card">', unsafe_allow_html=True)
        st.subheader("Prediction Result")
        if str(predicted_label).strip().lower() == "yes":
            st.error("Prediction: Employee is likely to leave (Attrition: Yes)")
        else:
            st.success("Prediction: Employee is likely to stay (Attrition: No)")

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(final_input)[0]
            class_labels = label_encoder.inverse_transform(model.classes_)
            probability_df = pd.DataFrame({
                "Outcome": class_labels,
                "Probability": probabilities
            })
            st.write("Prediction probabilities")
            st.bar_chart(probability_df.set_index("Outcome"))
        st.markdown('</div>', unsafe_allow_html=True)

    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.caption(
            "Check that scaler.pkl is the original fitted MinMaxScaler for the 20 numeric "
            "columns listed in this app, and that the preprocessing order matches training."
        )

st.caption("Note: This prediction is based on the model's learned patterns and should not be used as the sole basis for employment decisions.")
