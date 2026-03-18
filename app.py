import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Title
st.title("Diabetes Prediction App")

# Load dataset
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigree","Age","Outcome"]

df = pd.read_csv(url, names=columns)

# Data cleaning
cols = ["Glucose", "BloodPressure", "BMI"]
for col in cols:
    df[col] = df[col].replace(0, np.nan)

df.fillna(df.mean(), inplace=True)

# Split data
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Sidebar inputs
st.sidebar.header("Enter Patient Details")

preg = st.sidebar.number_input("Pregnancies", 0, 20, 1)
glucose = st.sidebar.number_input("Glucose", 0, 200, 120)
bp = st.sidebar.number_input("Blood Pressure", 0, 150, 70)
skin = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.number_input("Insulin", 0, 900, 80)
bmi = st.sidebar.number_input("BMI", 0.0, 70.0, 25.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.sidebar.number_input("Age", 1, 100, 30)

# Create input dataframe
input_data = pd.DataFrame([[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
columns=["Pregnancies","Glucose","BloodPressure","SkinThickness","Insulin","BMI","DiabetesPedigree","Age"])

# Predict button (UPDATED BLOCK)
if st.button("Predict"):
    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)

    # Feature importance
    importance = model.coef_[0]
    features = X.columns

    # Sort features by importance
    feature_impact = sorted(zip(features, importance), key=lambda x: abs(x[1]), reverse=True)

    # Prediction result
    if prediction[0] == 1:
        st.error(f"⚠️ Patient is likely Diabetic (Risk: {prob[0][1]*100:.2f}%)")
    else:
        st.success(f"✅ Patient is Not Diabetic (Confidence: {prob[0][0]*100:.2f}%)")

    # Explanation
    st.write("### Why this prediction?")
    st.write("The result is mainly influenced by:")

    for f, imp in feature_impact[:3]:
        st.write(f"- {f} has strong influence")