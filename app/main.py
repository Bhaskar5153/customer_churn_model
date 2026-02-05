import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# -------------------------------
# Load trained pipeline
# -------------------------------
MODEL_PATH = r"C:\Users\Priya Bhaskar\OneDrive\Documents\project_17_customer_churn\customer_churn_model\app\notebook\artifacts\Logistic Regression_churn_model.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        best_pipeline = pickle.load(f)
except Exception as e:
    raise RuntimeError(f"Error loading model pipeline: {e}")

# -------------------------------
# FastAPI app
# -------------------------------
app = FastAPI(title="Customer Churn Prediction API", version="1.0")

# -------------------------------
# Pydantic Schemas
# -------------------------------
class CustomerFeatures(BaseModel):
    plan_type: str
    monthly_fee: float
    avg_weekly_usage_hours: float
    support_tickets: int
    payment_failures: int
    tenure_months: int
    last_login_days_ago: int
    account_age_days: int

class PredictionResponse(BaseModel):
    predicted_churn_proba: List[float]
    predicted_churn: List[str]

# -------------------------------
# API Endpoint
# -------------------------------
@app.post("/predict", response_model=PredictionResponse)
def predict(customers: List[CustomerFeatures]):
    """
    Predict churn probability and label for given customers.
    Accepts a list of customer feature objects and returns predictions.
    """
    try:
        # Convert list of Pydantic models to DataFrame
        input_df = pd.DataFrame([c.dict() for c in customers])

        # Predict churn probabilities and labels
        churn_proba = best_pipeline.predict_proba(input_df)[:, 1]
        churn_pred = best_pipeline.predict(input_df)

        # Map predictions directly to Yes/No
        churn_labels = ["Yes" if p == 1 else "No" for p in churn_pred]

        return PredictionResponse(
            predicted_churn_proba=[float(p) for p in churn_proba],
            predicted_churn=churn_labels
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")