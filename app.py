import numpy as np
import pandas as pd
import streamlit as st

st.title("Cardiovascular Disease Dashboard")

# Load and clean the data
df = pd.read_csv("cardio_train.csv", sep=";")
df["age"] = df["age"] / 365.25  # convert days to years
df = df[df["ap_hi"].between(80, 250) & df["ap_lo"].between(40, 150)]
df = df[df["ap_hi"] > df["ap_lo"]]
df = df[df["height"].between(120, 220) & df["weight"].between(30, 200)]

# Numbers learned by the Logistic Regression model during training
# Order: age, gender, height, weight, ap_hi, ap_lo,
#        cholesterol, gluc, smoke, alco, active
mean = np.array([53.2683, 1.3484, 164.4176, 74.1559, 126.6694, 81.3004,
                 1.3659, 1.2272, 0.0877, 0.0529, 0.8034])
scale = np.array([6.7721, 0.4765, 7.8909, 14.3594, 16.6919, 9.4382,
                  0.6800, 0.5735, 0.2829, 0.2239, 0.3974])
coef = np.array([0.3523, -0.0066, -0.0235, 0.1494, 0.9288, 0.1020,
                 0.3346, -0.0618, -0.0435, -0.0433, -0.0932])
intercept = 0.0272

tab1, tab2, tab3 = st.tabs(["Data", "Model", "Predict"])

with tab1:
    st.metric("Patients", len(df))
    st.subheader("Patients by gender")
    st.bar_chart(df["gender"].map({1: "Woman", 2: "Man"}).value_counts())
    st.subheader("Patients by age group")
    st.bar_chart((df["age"] // 5 * 5).astype(int).value_counts().sort_index())
    st.subheader("Cardiovascular disease (%) by cholesterol level")
    st.bar_chart(df.groupby("cholesterol")["cardio"].mean() * 100)
    st.caption("1 = normal, 2 = above normal, 3 = well above normal")

with tab2:
    st.write("Model: **Logistic Regression**")
    st.metric("Accuracy", "73.2%")
    st.metric("Precision", "75.8%")
    st.metric("Recall", "67.3%")

with tab3:
    age = st.number_input("Age", 30, 65, 50)
    gender = st.selectbox("Gender", ["Woman", "Man"])
    height = st.number_input("Height (cm)", 120, 220, 165)
    weight = st.number_input("Weight (kg)", 30, 200, 70)
    ap_hi = st.number_input("Systolic blood pressure", 80, 250, 120)
    ap_lo = st.number_input("Diastolic blood pressure", 40, 150, 80)
    cholesterol = st.selectbox("Cholesterol (1 = normal, 3 = very high)", [1, 2, 3])
    gluc = st.selectbox("Glucose (1 = normal, 3 = very high)", [1, 2, 3])
    smoke = st.checkbox("Smokes")
    alco = st.checkbox("Drinks alcohol")
    active = st.checkbox("Physically active")

    if st.button("Predict"):
        patient = np.array([age, 1 if gender == "Woman" else 2, height, weight,
                            ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active])
        z = np.dot((patient - mean) / scale, coef) + intercept
        chance = 1 / (1 + np.exp(-z))
        if chance >= 0.5:
            st.warning(f"Cardiovascular disease likely ({chance:.0%})")
        else:
            st.success(f"Cardiovascular disease unlikely ({chance:.0%})")
        st.caption("For learning only. This is not a medical diagnosis.")