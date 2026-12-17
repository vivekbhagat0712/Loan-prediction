import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Keep Logistic_model.pkl in the same folder as this app.py file.
MODEL_PATH = Path(__file__).parent / "Logistic_model.pkl"

st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🏦 Loan Approval Prediction")
st.write("Enter the applicant details below to predict the likely loan decision.")

try:
    model = load_model()
except Exception as exc:
    st.error("The model could not be loaded. Check that Logistic_model.pkl is in the same folder as app.py.")
    st.exception(exc)
    st.stop()

with st.form("loan_prediction_form"):
    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        married = st.selectbox("Married", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
        education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        self_employed = st.selectbox("Self Employed", ["No", "Yes"])
        property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    with col2:
        applicant_income = st.number_input("Applicant Income (monthly)", min_value=0, value=5000, step=500)
        coapplicant_income = st.number_input("Co-applicant Income (monthly)", min_value=0.0, value=0.0, step=500.0)
        loan_amount = st.number_input("Loan Amount (in thousands)", min_value=0.0, value=120.0, step=10.0)
        loan_term = st.selectbox("Loan Amount Term (months)", [360, 180, 240, 120, 60, 300])
        credit_history = st.selectbox("Credit History", ["Good (1)", "Poor (0)"])

    submitted = st.form_submit_button("Predict Loan Status", use_container_width=True)

if submitted:
    # These mappings follow the usual alphabetical LabelEncoder ordering
    # for the categorical columns in the commonly used loan prediction dataset.
    # Confirm them against the preprocessing used when training your model.
    encoded_input = pd.DataFrame([{
        "Gender": 1 if gender == "Male" else 0,
        "Married": 1 if married == "Yes" else 0,
        "Dependents": 3 if dependents == "3+" else int(dependents),
        "Education": 0 if education == "Graduate" else 1,
        "Self_Employed": 1 if self_employed == "Yes" else 0,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": 1 if credit_history.startswith("Good") else 0,
        "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2}[property_area]
    }])

    # Preserve the exact feature order expected by the saved estimator.
    expected_features = list(getattr(model, "feature_names_in_", encoded_input.columns))
    encoded_input = encoded_input[expected_features]

    try:
        prediction = model.predict(encoded_input)[0]
        probability = model.predict_proba(encoded_input)[0]
        classes = list(model.classes_)
        approval_probability = float(probability[classes.index(1)]) if 1 in classes else None

        st.subheader("Prediction Result")
        if int(prediction) == 1:
            st.success("Likely Loan Approved ✅")
        else:
            st.error("Likely Loan Not Approved ❌")

        if approval_probability is not None:
            st.metric("Estimated approval probability", f"{approval_probability:.1%}")

        st.caption("This is a machine-learning estimate, not a guarantee of a lender's decision.")
    except Exception as exc:
        st.error("Prediction failed. Check that the input encoding and feature order match the model's training preprocessing.")
        st.exception(exc)
