import joblib
import pandas as pd
from pathlib import Path
from src.features import prepare_features   # adjust import if running differently

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "churn_pipeline.pkl"

def load_model(path=MODEL_PATH):
    return joblib.load(path)

def predict_churn(model, customer_data: pd.DataFrame):
    customer_data = prepare_features(customer_data)   # <-- add this line
    proba = model.predict_proba(customer_data)[:, 1]
    return proba

def predict_with_threshold(model, customer_data: pd.DataFrame, threshold=0.17):
    proba = predict_churn(model, customer_data)
    prediction = (proba >= threshold).astype(int)
    return prediction, proba