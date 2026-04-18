import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal

app = FastAPI(title="Cargo Spoilage Prediction API")

MODEL_PATH = "models/spoilage_model.pkl"
PREPROCESSOR_PATH = "models/preprocessor.pkl"

model = None
preprocessor = None

@app.on_event("startup")
def load_assets():
    """
    Loads machine learning models on startup into memory.
    """
    global model, preprocessor
    try:
        model = joblib.load(MODEL_PATH)
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        print("Model and preprocessor successfully loaded into memory.")
    except Exception as e:
        print(f"Warning: Could not load models upon startup: {e}")

class CargoData(BaseModel):
    cargo_type: Literal['tomatoes', 'mangoes', 'fish', 'pepper', 'yam', 'plantain']
    temperature_celsius: float
    humidity_percent: float
    transit_hours: int
    handling_stops: int
    storage_condition: Literal['refrigerated', 'ambient']
    season: Literal['dry', 'wet']
    weight_kg: float
    origin_state: str

@app.get("/health")
def health_check():
    """Returns the operational status of the service."""
    if model is None or preprocessor is None:
        return {"status": "degraded", "detail": "ML assets not loaded."}
    return {"status": "healthy"}

@app.post("/predict")
def predict_spoilage(payload: CargoData):
    """
    Predicts the likelihood of perishable agricultural cargo spoiling in transit.
    """
    if model is None or preprocessor is None:
        raise HTTPException(status_code=500, detail="Models missing on the server.")
        
    try:
        # Convert dictionary to DataFrame for scikit-learn
        df = pd.DataFrame([payload.model_dump()])
        
        # Transform inputs
        X_proc = preprocessor.transform(df)
        
        # Predict probability
        probability = float(model.predict_proba(X_proc)[0, 1])
        
        # Logic for Output
        if probability >= 0.70:
            risk = "High"
            recommendation = "Prioritize immediate cold storage or expedite distribution to avoid total loss."
        elif probability >= 0.40:
            risk = "Medium"
            recommendation = "Review packaging constraints, verify cooling protocols, and monitor dynamically."
        else:
            risk = "Low"
            recommendation = "Standard operating procedures are adequate."
            
        return {
            "spoilage_risk": risk,
            "probability": round(probability, 4),
            "recommendation": recommendation
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
