from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(title="Credit Card Fraud Detection API")

MODEL_PATH = Path("models/fraud_xgboost_pipeline.joblib")
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(transaction: dict):
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not found. Run 'python -m src.train' first.",
        )
    try:
        df = pd.DataFrame([transaction])
        pred = int(model.predict(df)[0])
        prob = float(model.predict_proba(df)[0][1])
        return {
            "prediction": "Fraud" if pred == 1 else "Normal",
            "fraud_probability": round(prob, 4),
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))