import streamlit as st
import pandas as pd
import joblib


# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# =========================
# LOAD MODEL
# =========================

model = joblib.load("model/customer_churn_model.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")


# =========================
# TITLE
# =========================

st.title("📊 Customer Churn Prediction")
st.write(
    "Predict whether a customer is likely to churn based on their "
    "service and account information."
)

st.divider()


# =========================
# CUSTOMER INFORMATION
# =========================

st.subheader("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Female", "Male"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )


with col2:
    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=100,
        value=12
    )

    phone_service = st.selectbox(
        "Phone Service",
        ["No", "Yes"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )


with col3:
    monthly_charges = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=monthly_charges * tenure
    )

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Credit card (automatic)"
        ]
    )


st.divider()


# =========================
# SERVICES
# =========================

st.subheader("🛡️ Services")

col1, col2, col3 = st.columns(3)

with col1:
    online_security = st.selectbox(
        "Online Security",
        ["No", "Yes", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["No", "Yes", "No internet service"]
    )

with col2:
    device_protection = st.selectbox(
        "Device Protection",
        ["No", "Yes", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["No", "Yes", "No internet service"]
    )

with col3:
    streaming_tv = st.selectbox(
        "Streaming TV",
        ["No", "Yes", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes", "No internet service"]
    )

paperless_billing = st.selectbox(
    "Paperless Billing",
    ["No", "Yes"]
)


st.divider()


# =========================
# CREATE INPUT DATA
# =========================

if st.button(
    "🔮 Predict Customer Churn",
    use_container_width=True
):

    customer = {
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,

        "gender_Male": 1 if gender == "Male" else 0,
        "Partner_Yes": 1 if partner == "Yes" else 0,
        "Dependents_Yes": 1 if dependents == "Yes" else 0,

        "PhoneService_Yes": 1 if phone_service == "Yes" else 0,

        "MultipleLines_No phone service":
            1 if multiple_lines == "No phone service" else 0,

        "MultipleLines_Yes":
            1 if multiple_lines == "Yes" else 0,

        "InternetService_Fiber optic":
            1 if internet_service == "Fiber optic" else 0,

        "InternetService_No":
            1 if internet_service == "No" else 0,

        "OnlineSecurity_No internet service":
            1 if online_security == "No internet service" else 0,

        "OnlineSecurity_Yes":
            1 if online_security == "Yes" else 0,

        "OnlineBackup_No internet service":
            1 if online_backup == "No internet service" else 0,

        "OnlineBackup_Yes":
            1 if online_backup == "Yes" else 0,

        "DeviceProtection_No internet service":
            1 if device_protection == "No internet service" else 0,

        "DeviceProtection_Yes":
            1 if device_protection == "Yes" else 0,

        "TechSupport_No internet service":
            1 if tech_support == "No internet service" else 0,

        "TechSupport_Yes":
            1 if tech_support == "Yes" else 0,

        "StreamingTV_No internet service":
            1 if streaming_tv == "No internet service" else 0,

        "StreamingTV_Yes":
            1 if streaming_tv == "Yes" else 0,

        "StreamingMovies_No internet service":
            1 if streaming_movies == "No internet service" else 0,

        "StreamingMovies_Yes":
            1 if streaming_movies == "Yes" else 0,

        "Contract_One year":
            1 if contract == "One year" else 0,

        "Contract_Two year":
            1 if contract == "Two year" else 0,

        "PaperlessBilling_Yes":
            1 if paperless_billing == "Yes" else 0,

        "PaymentMethod_Credit card (automatic)":
            1 if payment_method == "Credit card (automatic)" else 0,

        "PaymentMethod_Electronic check":
            1 if payment_method == "Electronic check" else 0,

        "PaymentMethod_Mailed check":
            1 if payment_method == "Mailed check" else 0,
    }

    # Convert dictionary to DataFrame
    input_df = pd.DataFrame([customer])

    # Ensure exact feature order
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # =========================
    # PREDICTION
    # =========================

    prediction = model.predict(input_df)[0]

    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    st.subheader("📈 Prediction Result")

    if prediction == 1:

        st.error("⚠️ High Churn Risk")

        st.write(
            f"This customer is likely to churn."
        )

        st.metric(
            "Churn Probability",
            f"{probability:.1%}"
        )

    else:

        st.success("✅ Low Churn Risk")

        st.write(
            f"This customer is likely to stay."
        )

        st.metric(
            "Churn Probability",
            f"{probability:.1%}"
        )