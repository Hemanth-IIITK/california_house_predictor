import joblib
import pandas as pd
import streamlit as  st
model=joblib.load("model.joblib")
scaler=joblib.load("scaler.joblib")
st.title("California House Price Predictor")
st.write("Enter the house details below to predict its estimated median value.")
med_inc = st.number_input("Median Income (in $10,000s)", min_value=0.0, value=3.5)
house_age = st.number_input("House Age (years)", min_value=1.0, max_value=100.0, value=25.0)
ave_rooms = st.number_input("Average Rooms", min_value=1.0, value=5.0)
ave_bedrms = st.number_input("Average Bedrooms", min_value=0.5, value=1.0)
if st.button("Predict Price"):
    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,}])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0] * 100000
    if prediction < 0:
        st.warning("The model predicted a negative value for these extreme inputs.")
    else:
        st.success(f"Estimated House Price: **${prediction:,.2f}**")
