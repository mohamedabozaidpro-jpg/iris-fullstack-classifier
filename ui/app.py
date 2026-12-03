import os

import requests
import streamlit as st

# Inside Docker Compose the API is reachable by its service name, not localhost.
API_URL = os.getenv("API_URL", "http://api:8000")

st.set_page_config(page_title="Iris Classifier", page_icon="🌸")
st.title("🌸 Iris Species Classifier")
st.write("Enter the four flower measurements (in centimetres) and get the predicted species.")

with st.form("iris_form"):
    col1, col2 = st.columns(2)
    with col1:
        sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, max_value=10.0, value=5.1, step=0.1)
        petal_length = st.number_input("Petal length (cm)", min_value=0.0, max_value=10.0, value=1.4, step=0.1)
    with col2:
        sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
        petal_width = st.number_input("Petal width (cm)", min_value=0.0, max_value=10.0, value=0.2, step=0.1)
    submitted = st.form_submit_button("Predict")

if submitted:
    payload = {"feature_array": [round(v, 1) for v in (sepal_length, sepal_width, petal_length, petal_width)]}
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        prediction = response.json()["prediction"]
        st.success(f"Predicted species: **{prediction['class_name'].capitalize()}**")
    except requests.exceptions.RequestException as exc:
        st.error(f"Could not get a prediction from the API: {exc}")
