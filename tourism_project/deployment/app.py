import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)

model_path = os.path.join(os.path.dirname(__file__), "best_machine_ProdTaken_model_v1.joblib")

model = joblib.load(model_path)

st.title("Wellness tourism package purchase prediction App")
st.write("""
This application predicts whether a customer will purchase the newly introduced Wellness Tourism Package before contacting them
""")

# Numeric Features
Age = st.number_input("Age", min_value=18, max_value=100, value=35)

CityTier = st.selectbox(
    "City Tier",
    [1, 2, 3]
)

DurationOfPitch = st.number_input(
    "Duration Of Pitch (minutes)",
    min_value=0,
    max_value=1000,
    value=20
)

NumberOfPersonVisiting = st.number_input(
    "Number Of Persons Visiting",
    min_value=1,
    max_value=20,
    value=2
)

NumberOfFollowups = st.number_input(
    "Number Of Followups",
    min_value=0,
    max_value=20,
    value=2
)

PreferredPropertyStar = st.selectbox(
    "Preferred Property Star",
    [3, 4, 5]
)

NumberOfTrips = st.number_input(
    "Number Of Trips",
    min_value=0,
    max_value=50,
    value=2
)

PitchSatisfactionScore = st.selectbox(
    "Pitch Satisfaction Score",
    [1, 2, 3, 4, 5]
)

NumberOfChildrenVisiting = st.number_input(
    "Number Of Children Visiting",
    min_value=0,
    max_value=10,
    value=0
)

MonthlyIncome = st.number_input(
    "Monthly Income",
    min_value=0,
    value=30000
)

# Binary Features
Passport = st.selectbox(
    "Has Passport",
    [0, 1]
)

OwnCar = st.selectbox(
    "Owns Car",
    [0, 1]
)

# Categorical Features
TypeofContact = st.selectbox(
    "Type of Contact",
    ["Self Enquiry", "Company Invited"]
)

Occupation = st.selectbox(
    "Occupation",
    ["Salaried", "Small Business", "Large Business", "Free Lancer"]
)

Gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)

ProductPitched = st.selectbox(
    "Product Pitched",
    ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
)

MaritalStatus = st.selectbox(
    "Marital Status",
    ["Single", "Married", "Divorced"]
)

Designation = st.selectbox(
    "Designation",
    ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
)

input_data = pd.DataFrame([{
    "Age": Age,
    "CityTier": CityTier,
    "DurationOfPitch": DurationOfPitch,
    "NumberOfPersonVisiting": NumberOfPersonVisiting,
    "NumberOfFollowups": NumberOfFollowups,
    "PreferredPropertyStar": PreferredPropertyStar,
    "NumberOfTrips": NumberOfTrips,
    "PitchSatisfactionScore": PitchSatisfactionScore,
    "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
    "MonthlyIncome": MonthlyIncome,
    "Passport": Passport,
    "OwnCar": OwnCar,
    "TypeofContact": TypeofContact,
    "Occupation": Occupation,
    "Gender": Gender,
    "ProductPitched": ProductPitched,
    "MaritalStatus": MaritalStatus,
    "Designation": Designation
}])

if st.button("Predict Purchase"):
    prediction = model.predict(input_data)[0]

    result = (
        "Customer Likely to Purchase Wellness Tourism Package"
        if prediction == 1
        else "Customer Unlikely to Purchase Wellness Tourism Package"
    )

    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
