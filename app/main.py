from fastapi import FastAPI
import pandas as pd
import os
import sys

sys.path.append('..')
from src.predict import load_model, predict_with_threshold
from app.schemas import CustomerInput, ChurnPrediction

app = FastAPI(title="Customer Churn Prediction API")

model = load_model()
THRESHOLD = 0.17

@app.get("/")
def root():
    return {"status": "Churn prediction API is running"}

@app.post("/predict", response_model=ChurnPrediction)
def predict(customer: CustomerInput):
    input_df = pd.DataFrame([customer.dict()])
    prediction, proba = predict_with_threshold(model, input_df, threshold=THRESHOLD)

    risk_level = "High" if proba[0] >= 0.5 else "Medium" if proba[0] >= THRESHOLD else "Low"

    return ChurnPrediction(
        churn_probability=round(float(proba[0]), 4),
        churn_prediction=int(prediction[0]),
        risk_level=risk_level
    )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)