"""
CardioRisk - Cardiovascular Disease Risk Predictor (Streamlit web app)
======================================================================
Bonus task (section 6) of the PBL project.

How to run (after running the notebook, which creates cardio_model.pkl):
    pip install streamlit pandas scikit-learn xgboost joblib
    streamlit run app.py

The app needs these files in the same folder:
    cardio_model.pkl   (required)
    model_comparison.csv and the figure PNGs from the notebook (optional, for the
    "Data insights" and "Model performance" pages)
"""

import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CardioRisk", page_icon="❤️", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("cardio_model.pkl")


bundle = load_model()
model = bundle["model"]
FEATURES = bundle["features"]


# ---------------------------------------------------------------------------
# Feature engineering: must be IDENTICAL to cardio_analysis.py
# ---------------------------------------------------------------------------
def bp_category(sys_bp, dia_bp):
    if sys_bp >= 140 or dia_bp >= 90:
        return 3
    if sys_bp >= 130 or dia_bp >= 80:
        return 2
    if sys_bp >= 120:
        return 1
    return 0


BP_LABELS = {0: "Normal", 1: "Elevated", 2: "Hypertension stage 1", 3: "Hypertension stage 2"}


def bmi_label(bmi):
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal weight"
    if bmi < 30:
        return "Overweight"
    return "Obese"


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
page = st.sidebar.radio("Navigation", ["Risk predictor", "Data insights", "Model performance", "About"])
st.sidebar.markdown("---")
st.sidebar.caption(f"Model in use: **{bundle['model_name']}**")
st.sidebar.caption("For educational purposes only. Not a medical diagnosis.")

# ===========================================================================
# PAGE 1: RISK PREDICTOR
# ===========================================================================
if page == "Risk predictor":
    st.title("❤️ CardioRisk: Cardiovascular Disease Risk Predictor")
    st.write("Enter the patient's details to estimate their risk of cardiovascular disease.")

    with st.form("patient_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Personal")
            age = st.number_input("Age (years)", 30, 70, 50)
            gender = st.radio("Sex", ["Woman", "Man"], horizontal=True)
            height = st.number_input("Height (cm)", 140, 210, 165)
            weight = st.number_input("Weight (kg)", 40, 200, 70)
        with c2:
            st.subheader("Examination")
            ap_hi = st.number_input("Systolic blood pressure (mmHg)", 90, 250, 120)
            ap_lo = st.number_input("Diastolic blood pressure (mmHg)", 60, 150, 80)
            chol_txt = st.selectbox("Cholesterol", ["Normal", "Above normal", "Well above normal"])
            gluc_txt = st.selectbox("Glucose", ["Normal", "Above normal", "Well above normal"])
        with c3:
            st.subheader("Lifestyle")
            smoke = st.checkbox("Smokes")
            alco = st.checkbox("Drinks alcohol")
            active = st.checkbox("Physically active", value=True)
        submitted = st.form_submit_button("Predict risk", type="primary")

    if submitted:
        if ap_lo >= ap_hi:
            st.error("Diastolic pressure must be lower than systolic pressure. Please check the values.")
            st.stop()

        levels = {"Normal": 1, "Above normal": 2, "Well above normal": 3}
        bmi = round(weight / (height / 100) ** 2, 1)
        bp_cat = bp_category(ap_hi, ap_lo)
        patient = pd.DataFrame([{
            "age_years": age,
            "male": 1 if gender == "Man" else 0,
            "bmi": bmi,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "pulse_pressure": ap_hi - ap_lo,
            "bp_category": bp_cat,
            "cholesterol": levels[chol_txt],
            "gluc": levels[gluc_txt],
            "smoke": int(smoke),
            "alco": int(alco),
            "active": int(active),
        }])[FEATURES]

        prob = float(model.predict_proba(patient)[0, 1])

        if prob >= 0.65:
            level, color = "HIGH RISK", "#d9534f"
        elif prob >= 0.40:
            level, color = "MODERATE RISK", "#f0ad4e"
        else:
            level, color = "LOW RISK", "#5cb85c"

        st.markdown("---")
        r1, r2, r3 = st.columns(3)
        r1.markdown(
            f"<div style='background:{color};padding:20px;border-radius:10px;text-align:center;color:white'>"
            f"<h2 style='margin:0;color:white'>{prob * 100:.0f}%</h2><b>{level}</b></div>",
            unsafe_allow_html=True)
        r2.metric("BMI", bmi, bmi_label(bmi), delta_color="off")
        r3.metric("Blood pressure", f"{ap_hi}/{ap_lo}", BP_LABELS[bp_cat], delta_color="off")
        st.progress(prob)

        # Simple, rule-based explanation of risk factors present
        st.subheader("Risk factors identified")
        factors = []
        if bp_cat >= 2:
            factors.append(f"Raised blood pressure ({BP_LABELS[bp_cat]})")
        if age >= 55:
            factors.append("Age 55 or older")
        if levels[chol_txt] > 1:
            factors.append(f"Cholesterol: {chol_txt.lower()}")
        if levels[gluc_txt] > 1:
            factors.append(f"Glucose: {gluc_txt.lower()}")
        if bmi >= 30:
            factors.append("Obesity (BMI 30 or more)")
        elif bmi >= 25:
            factors.append("Overweight (BMI 25-29.9)")
        if smoke:
            factors.append("Smoking")
        if not active:
            factors.append("Physical inactivity")
        if factors:
            for f in factors:
                st.write(f"- {f}")
        else:
            st.write("No major risk factors identified from the information given.")

        st.info("This tool is a student machine learning project and is not a substitute "
                "for professional medical advice. Please consult a health worker.")

# ===========================================================================
# PAGE 2: DATA INSIGHTS
# ===========================================================================
elif page == "Data insights":
    st.title("Data insights")
    st.write("Exploratory analysis of the Cardiovascular Disease Dataset (Kaggle, ~70,000 patients).")
    figs = [
        ("fig3_target.png", "Target distribution"),
        ("fig4_age.png", "Age distribution by CVD status"),
        ("fig5_numeric_by_cvd.png", "Clinical measurements by CVD status"),
        ("fig6_cvd_rate_by_category.png", "CVD rate by category"),
        ("fig7_correlation.png", "Correlation matrix"),
    ]
    for path, caption in figs:
        if os.path.exists(path):
            st.image(path, caption=caption, width="stretch")
        else:
            st.warning(f"{path} not found. Put it in the same folder as app.py.")

# ===========================================================================
# PAGE 3: MODEL PERFORMANCE
# ===========================================================================
elif page == "Model performance":
    st.title("Model performance")
    if os.path.exists("model_comparison.csv"):
        st.subheader("Comparison of models on the test set")
        st.dataframe(pd.read_csv("model_comparison.csv").rename(columns={"Unnamed: 0": "Model"}).round(4), hide_index=True,
                     width="stretch")
    for path, caption in [
        ("all_roc_curves.png", "ROC curves"),
        ("all_confusion_matrices.png", "Confusion matrices"),
        ("all_feature_importance.png", "Feature importance"),
    ]:
        if os.path.exists(path):
            st.image(path, caption=caption, width="stretch")

# ===========================================================================
# PAGE 4: ABOUT
# ===========================================================================
else:
    st.title("About this project")
    st.markdown(
        """
**Goal:** predict the presence of cardiovascular disease (CVD) from routine,
low-cost clinical measurements, to support early screening in resource-limited settings.

**Data:** Cardiovascular Disease Dataset (Kaggle), about 70,000 patient records with
age, sex, height, weight, blood pressure, cholesterol, glucose and lifestyle factors.

**Method:** data cleaning, feature engineering (BMI, pulse pressure, blood pressure
category), and comparison of Logistic Regression, Decision Tree, Random Forest and
XGBoost, tuned with 5-fold cross-validation.

**Limitations:** the data's country of origin is not documented and it is not African
data; lifestyle factors are self-reported; cholesterol and glucose are only given as
categories.
"""
    )
