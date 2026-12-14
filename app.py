
import streamlit as st
import pandas as pd
import joblib

# Load saved models
lr_model = joblib.load("logistic_model.pkl")
dt_model = joblib.load("decision_tree_model.pkl")
knn_model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Employee Attrition Prediction")
st.write("Predict whether an employee will leave the company.")

st.subheader("Enter Employee Details")

age = st.number_input("Age", 18, 65, 30)
salary = st.number_input("Monthly Income", 1000, 200000, 5000)
satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4])
overtime = st.selectbox("OverTime", ["Yes", "No"])
years = st.number_input("Years At Company", 0, 50, 3)

model_choice = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Decision Tree", "KNN"]
)

if st.button("Predict Attrition"):

    input_data = pd.DataFrame([[
        age,
        salary,
        satisfaction,
        1 if overtime == "Yes" else 0,
        years
    ]], columns=[
        "Age", "MonthlyIncome", "JobSatisfaction",
        "OverTime", "YearsAtCompany"
    ])

    if model_choice == "Logistic Regression":
        prediction = lr_model.predict(input_data)

    elif model_choice == "Decision Tree":
        prediction = dt_model.predict(input_data)

    else:
        scaled_data = scaler.transform(input_data)
        prediction = knn_model.predict(scaled_data)

    st.subheader("Prediction Result")

    if prediction[0] == 1:
        st.error("Employee may leave the company.")
    else:
        st.success("Employee is likely to stay.")
