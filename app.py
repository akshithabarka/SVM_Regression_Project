import streamlit as st
import numpy as np

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

# Load dataset and train model
iris = load_iris()

X = iris.data
y = iris.target

model = LogisticRegression(max_iter=200)
model.fit(X, y)

st.set_page_config(page_title="Iris Logistic Regression", layout="centered")

st.title("🌸 Iris Flower Prediction App")
st.write("Predict Iris flower species using Logistic Regression")

st.sidebar.header("Input Features")

# User Inputs
sepal_length = st.sidebar.slider("Sepal Length", 4.0, 8.0, 5.4)
sepal_width = st.sidebar.slider("Sepal Width", 2.0, 4.5, 3.4)
petal_length = st.sidebar.slider("Petal Length", 1.0, 7.0, 1.3)
petal_width = st.sidebar.slider("Petal Width", 0.1, 2.5, 0.2)

# Predict Button
if st.button("Predict Species"):

    features = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)

    species = ["Setosa", "Versicolor", "Virginica"]

    st.success(f"Predicted Species: {species[prediction]}")

    st.subheader("Prediction Probability")

    for i, prob in enumerate(probability[0]):
        st.write(f"{species[i]}: {prob:.2f}")
