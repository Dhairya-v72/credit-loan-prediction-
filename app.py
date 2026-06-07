import streamlit as st
import pickle
import pandas as pd

# Load files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# Page Config
st.set_page_config(
    page_title="Credit Loan Approval Predictor",
    page_icon="🏦",
    layout="wide"
)

# Sidebar
with st.sidebar:
    st.header("📌 Project Information")

    st.write("""
    **Model:** Gaussian Naive Bayes

    **Accuracy:** 86.8%

    **Features Used:** 27

    **Built With:**
    - Python
    - Scikit-Learn
    - Streamlit
    """)

# Title
st.title("🏦 Credit Loan Approval Prediction System")

st.markdown("""
Predict whether a loan application is likely to be approved
based on applicant financial and personal details.
""")

st.divider()

# Financial Information
st.subheader("💰 Financial Information")

col1, col2 = st.columns(2)

with col1:
    applicant_income = st.number_input(
        "Applicant Income",
        min_value=0.0
    )

    coapplicant_income = st.number_input(
        "Co-applicant Income",
        min_value=0.0
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=0.0
    )

    savings = st.number_input(
        "Savings",
        min_value=0.0
    )

with col2:
    loan_amount = st.number_input(
        "Loan Amount",
        min_value=0.0
    )

    collateral_value = st.number_input(
        "Collateral Value",
        min_value=0.0
    )

    existing_loans = st.number_input(
        "Existing Loans",
        min_value=0
    )

    loan_term = st.number_input(
        "Loan Term (Months)",
        min_value=1
    )

# Personal Information
st.subheader("👤 Personal Information")

col3, col4 = st.columns(2)

with col3:
    age = st.number_input(
        "Age",
        min_value=18
    )

    dependents = st.number_input(
        "Dependents",
        min_value=0
    )

    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    marital = st.selectbox(
        "Marital Status",
        ["Married", "Single"]
    )

with col4:
    education = st.selectbox(
        "Education Level",
        ["Not Graduate", "Graduate"]
    )

    employment = st.selectbox(
        "Employment Status",
        ["Salaried", "Self-employed", "Unemployed"]
    )

    employer_category = st.selectbox(
        "Employer Category",
        ["Government", "MNC", "Private", "Unemployed"]
    )

# Loan Details
st.subheader("🏠 Loan Details")

col5, col6 = st.columns(2)

with col5:
    loan_purpose = st.selectbox(
        "Loan Purpose",
        ["Car", "Education", "Home", "Personal"]
    )

with col6:
    property_area = st.selectbox(
        "Property Area",
        ["Rural", "Semiurban", "Urban"]
    )

dti_ratio = st.slider(
    "DTI Ratio",
    min_value=0.0,
    max_value=1.0,
    value=0.30,
    step=0.01
)

# Prediction
if st.button("🔍 Predict Loan Approval", use_container_width=True):

    data = {
        'Applicant_Income': applicant_income,
        'Coapplicant_Income': coapplicant_income,
        'Age': age,
        'Dependents': dependents,
        'Credit_Score': credit_score,
        'Existing_Loans': existing_loans,
        'DTI_Ratio': dti_ratio,
        'Savings': savings,
        'Collateral_Value': collateral_value,
        'Loan_Amount': loan_amount,
        'Loan_Term': loan_term,
        'Education_Level': 0,
        'Employment_Status_Salaried': 0,
        'Employment_Status_Self-employed': 0,
        'Employment_Status_Unemployed': 0,
        'Marital_Status_Single': 0,
        'Loan_Purpose_Car': 0,
        'Loan_Purpose_Education': 0,
        'Loan_Purpose_Home': 0,
        'Loan_Purpose_Personal': 0,
        'Property_Area_Semiurban': 0,
        'Property_Area_Urban': 0,
        'Gender_Male': 0,
        'Employer_Category_Government': 0,
        'Employer_Category_MNC': 0,
        'Employer_Category_Private': 0,
        'Employer_Category_Unemployed': 0
    }

    # Education
    if education == "Graduate":
        data["Education_Level"] = 1

    # Employment
    if employment == "Salaried":
        data["Employment_Status_Salaried"] = 1
    elif employment == "Self-employed":
        data["Employment_Status_Self-employed"] = 1
    else:
        data["Employment_Status_Unemployed"] = 1

    # Marital Status
    if marital == "Single":
        data["Marital_Status_Single"] = 1

    # Loan Purpose
    if loan_purpose == "Car":
        data["Loan_Purpose_Car"] = 1
    elif loan_purpose == "Education":
        data["Loan_Purpose_Education"] = 1
    elif loan_purpose == "Home":
        data["Loan_Purpose_Home"] = 1
    else:
        data["Loan_Purpose_Personal"] = 1

    # Property Area
    if property_area == "Semiurban":
        data["Property_Area_Semiurban"] = 1
    elif property_area == "Urban":
        data["Property_Area_Urban"] = 1

    # Gender
    if gender == "Male":
        data["Gender_Male"] = 1

    # Employer Category
    if employer_category == "Government":
        data["Employer_Category_Government"] = 1
    elif employer_category == "MNC":
        data["Employer_Category_MNC"] = 1
    elif employer_category == "Private":
        data["Employer_Category_Private"] = 1
    else:
        data["Employer_Category_Unemployed"] = 1

    df = pd.DataFrame([data])

    # Maintain training feature order
    df = df[features]

    df_scaled = scaler.transform(df)

    prediction = model.predict(df_scaled)

    st.divider()

    if prediction[0] == 1:
        st.success("✅ Congratulations! Loan is likely to be Approved.")
        st.balloons()
    else:
        st.error("❌ Loan is likely to be Rejected.")

# Footer
st.divider()

st.caption(
    "Developed by Dhairya Vishwakarma | Credit Loan Approval Prediction System"
)