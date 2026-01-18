import streamlit as st
import numpy as np
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="CreditWise – Loan Approval",
    page_icon="💳",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- HEADER ----------------
st.markdown(
    "<h1 style='text-align: center;'>💳 CreditWise Loan Approval System</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center; color: grey;'>"
    "A Machine Learning based Loan Eligibility Predictor (Naive Bayes)"
    "</p>",
    unsafe_allow_html=True
)

st.divider()

# ---------------- USER INPUT SECTION ----------------
st.subheader("📋 Applicant Details")

col1, col2 = st.columns(2)

with col1:
    ApplicantIncome = st.number_input(
        "Applicant Income",
        min_value=0.0,
        help="Monthly income of the applicant"
    )

    LoanAmount = st.number_input(
        "Loan Amount",
        min_value=0.0,
        help="Loan amount requested"
    )

with col2:
    Loan_Amount_Term = st.number_input(
        "Loan Term (months)",
        min_value=0.0,
        help="Duration of loan repayment"
    )

    Credit_History = st.selectbox(
        "Credit History",
        options=[1.0, 0.0],
        format_func=lambda x: "Good Credit History" if x == 1.0 else "Poor / No Credit History",
        help="Whether applicant has a good repayment history"
    )

Property_Area = st.selectbox(
    "Property Area",
    ["Urban", "Semiurban", "Rural"],
    help="Location of property"
)

st.divider()

# ---------------- FEATURE VECTOR (27 FEATURES) ----------------
features = np.zeros(27)

# Numerical
features[0] = ApplicantIncome
features[2] = LoanAmount
features[3] = Loan_Amount_Term
features[4] = Credit_History

# Auto-filled defaults (based on most common values)
features[5] = 1        # Gender: Male
features[6] = 1        # Married: Yes
features[10] = 1       # Education: Graduate

# Property Area encoding
if Property_Area == "Urban":
    features[12] = 1
elif Property_Area == "Semiurban":
    features[13] = 1
else:
    features[14] = 1

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Loan Approval", use_container_width=True):
    X = features.reshape(1, -1)
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)

    st.divider()

    if prediction[0] == 1:
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")

    # ---------------- EXPLANATION ----------------
    st.subheader("🧠 How this decision was made")

    st.markdown("""
    - This system uses a **Naive Bayes Machine Learning model**.
    - The model was trained on **27 features** including income, credit history,
      education, marital status, and property details.
    - To keep the app simple, only the **most important inputs** are taken from the user.
    - Remaining features are **auto-filled using common values** from the dataset.
    - The final decision is based on **probabilistic classification**.
    """)


# ---------------- FOOTER ----------------
st.markdown(
    "<hr><p style='text-align: center; color: grey;'>"
    "Mini Project | Machine Learning | Streamlit Deployment"
    "</p>",
    unsafe_allow_html=True
)
