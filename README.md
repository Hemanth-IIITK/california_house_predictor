# California House Price Predictor

An interactive machine learning web application that predicts median house prices in California using 4 simple, user-friendly features. Built with **Scikit-Learn** and **Streamlit**.

## Live Demo
https://californiahousepredictor-dx95bqzhdlnbhddinuofrp.streamlit.app/

## Features Used
To keep the app easy to use without needing coordinates or census data, the model is trained on 4 key features from the California Housing dataset:
- **Median Income (MedInc)**: Median income in block group (in $10,000s)
- **House Age (HouseAge)**: Median house age in years
- **Average Rooms (AveRooms`**: Average number of rooms per household
- **Average Bedrooms (AveBedrms)**: Average number of bedrooms per household

## Tech Stack
- **Python**
- **Scikit-Learn** (SGDRegressor, StandardScaler)
- **Pandas**
- **Joblib** (model & scaler persistence)
- **Streamlit** (web interface & deployment)

## Project Structure
text
├── app.py              # Streamlit web app for making predictions
├── train.py            # Script to train and save the model & scaler
├── model.joblib        # Saved SGDRegressor model
├── scaler.joblib       # Saved StandardScaler
├── requirements.txt    # Python dependencies for deployment
└── README.md
