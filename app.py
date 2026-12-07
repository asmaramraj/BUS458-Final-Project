
import streamlit as st
import pandas as pd
import pickle

# Load model and preprocessing
with open("my_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("preprocessing.pkl", "rb") as file:
    prep = pickle.load(file)

st.title("Loan Approval Prediction")
st.write("Enter applicant information below.")

# Numeric inputs
fico = st.number_input("FICO Score", 300, 850, 650)
income = st.number_input("Monthly Income ($)", min_value=0, value=5000)
loan = st.number_input("Requested Loan ($)", min_value=0, value=20000)
housing = st.number_input("Monthly Housing Payment ($)", min_value=0, value=1200)

bankrupt = st.selectbox(
    "Ever Bankrupt or Foreclosed?",
    [0, 1]
)

# Categorical inputs
reason = st.selectbox(
    "Loan Reason",
    ["credit_card_refinancing", "debt_consolidation",
     "home_improvement", "major_purchase", "other",
     "Reference category"]
)

fico_group = st.selectbox(
    "FICO Score Group",
    ["poor", "fair", "good", "very_good",
     "Reference category"]
)

employment = st.selectbox(
    "Employment Status",
    ["part_time", "unemployed", "Reference category"]
)

sector = st.selectbox(
    "Employment Sector",
    ["communication_services", "consumer_discretionary",
     "consumer_staples", "energy", "financials",
     "health_care", "industrials",
     "information_technology", "materials",
     "real_estate", "utilities", "Reference category"]
)

lender = st.selectbox("Lender", ["A", "B", "C"])

# Make prediction
if st.button("Predict Approval"):

    # Create all 29 expected columns
    data = pd.DataFrame(0, index=[0], columns=prep["columns"])

    # Add numeric inputs
    data["FICO_score"] = fico
    data["Monthly_Gross_Income"] = income
    data["Requested_Loan_Amount"] = loan
    data["Monthly_Housing_Payment"] = housing
    data["Ever_Bankrupt_or_Foreclose"] = bankrupt

    # Add categorical inputs
    choices = {
        "Reason_": reason,
        "Fico_Score_group_": fico_group,
        "Employment_Status_": employment,
        "Employment_Sector_": sector,
        "Lender_": lender
    }

    for prefix, choice in choices.items():
        column = prefix + choice
        if column in data.columns:
            data[column] = 1

    # Apply preprocessing
    data = prep["imputer"].transform(data)
    data = prep["scaler"].transform(data)

    # Predict
    probability = model.predict_proba(data)[0][1]

    st.metric("Approval Probability", f"{probability:.1%}")

    if probability >= 0.5:
        st.success("Predicted: Approved")
    else:
        st.warning("Predicted: Denied")
