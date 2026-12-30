
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details to estimate "
    "the survival probability using Machine Learning."
)

st.divider()

st.subheader("Passenger Information")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Passenger Sex",
    ["female", "male"],
    horizontal=True
)

age = st.slider(
    "Passenger Age",
    1, 80, 30
)

fare = st.slider(
    "Ticket Fare",
    0, 500, 30
)

if st.button("Predict Survival", type="primary"):

    try:
        if not Path("model.joblib").exists():
            st.error("Model file is missing. Train the model first.")
            st.stop()

        model = load_model()

        input_data = pd.DataFrame(
            [[pclass, sex, age, fare]],
            columns=FEATURES
        )

        probabilities = model.predict_proba(input_data)[0]

        survived_index = list(model.classes_).index(1)

        chance = probabilities[survived_index]

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Survival Probability",
            f"{chance:.1%}"
        )

        st.progress(float(chance))

        if chance >= 0.5:
            st.success("The model predicts survival.")
        else:
            st.warning("The model predicts non-survival.")

        st.caption(
            "Educational example trained on the historical "
            "Titanic passenger dataset. This is not advice."
        )

    except FileNotFoundError:
        st.error("Model file not found. Please train the model first.")

    except Exception as error:
        st.error(f"Prediction could not be completed: {error}")
