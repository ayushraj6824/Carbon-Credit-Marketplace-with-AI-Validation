from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import uvicorn
import json

# Initialize Application
app = FastAPI(title="Carbon Credit Validation API")

# Add CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Try loading the model, anomaly models, and metrics
MODEL_PATH = "best_model.pkl"
ANOMALY_MODEL_IF_PATH = "anomaly_model_if.pkl"
ANOMALY_MODEL_SVM_PATH = "anomaly_model_svm.pkl"
METRICS_PATH = "metrics.json"

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Regression Model loaded successfully!")
except Exception as e:
    print(f"⚠️ Warning: Could not load model. Error: {e}")
    model = None

try:
    anomaly_model_if = joblib.load(ANOMALY_MODEL_IF_PATH)
    print("✅ Isolation Forest Anomaly Model loaded!")
except Exception as e:
    print(f"⚠️ Warning: Could not load isolation forest anomaly model. Error: {e}")
    anomaly_model_if = None

try:
    anomaly_model_svm = joblib.load(ANOMALY_MODEL_SVM_PATH)
    print("✅ One-Class SVM Anomaly Model loaded!")
except Exception as e:
    print(f"⚠️ Warning: Could not load oc_svm anomaly model. Error: {e}")
    anomaly_model_svm = None

try:
    with open(METRICS_PATH, "r") as f:
        metrics_data = json.load(f)
        model_mae = metrics_data.get("mae", 5.0)
        feature_importances = metrics_data.get("feature_importances", {})
    print(f"✅ Metrics loaded successfully! MAE: {model_mae:.4f}")
except Exception as e:
    print(f"⚠️ Warning: Could not load metrics. Error: {e}")
    model_mae = 5.0 # fallback
    feature_importances = {}

def generate_explanation(feature_importances):
    if feature_importances:
        top_features = list(feature_importances.keys())[:2]
        top_features_clean = [f.replace('_', ' ').replace('kWh', '').strip() for f in top_features]
        return f"Prediction primarily driven by {top_features_clean[0]} and {top_features_clean[1]}."
    return "Prediction based on provided operational metrics."

# Input Data Schema
class CompanyData(BaseModel):
    Sector: str
    Total_Energy_Consumption_kWh: float
    Renewable_Energy_Consumption_kWh: float
    NonRenewable_Energy_Consumption_kWh: float
    Production_Output_Units: float
    Supply_Chain_Transport_km: float
    Supply_Chain_Transport_Mode: str
    Raw_Material_Usage_kg: float
    Process_Efficiency_Percent: float
    Carbon_Reduction_Strategy: str
    Industry_Sectors: str
    Claimed_Carbon_Emission: float

# Constants
MODE_WEIGHTS = {
    'Ship': 1.0,
    'Rail': 1.5,
    'Truck': 3.0,
    'Air': 5.0
}

@app.get("/")
def home():
    return {"message": "Welcome to the Carbon Credit AI Validation System"}

@app.post("/predict")
def predict_emission(data: CompanyData):
    if not model:
        raise HTTPException(status_code=500, detail="Model is not loaded on the server.")
        
    try:
        # 1. Prepare data for model
        input_dict = data.dict()
        
        # Feature Engineering logic must match training exactly
        total_energy = input_dict['Total_Energy_Consumption_kWh']
        renewable = input_dict['Renewable_Energy_Consumption_kWh']
        
        input_dict['Renewable_Percentage'] = renewable / total_energy if total_energy > 0 else 0
        
        mode = input_dict['Supply_Chain_Transport_Mode']
        weight = MODE_WEIGHTS.get(mode, 2.0)
        input_dict['Transport_Impact_Score'] = input_dict['Supply_Chain_Transport_km'] * weight
        
        eff = input_dict['Process_Efficiency_Percent']
        out = input_dict['Production_Output_Units']
        input_dict['Efficiency_Adjusted_Output'] = out * (eff / 100.0)
        
        # Drop Claimed Carbon Emission as it's not a model feature
        claimed = input_dict.pop('Claimed_Carbon_Emission')
        
        # Convert to DataFrame
        df = pd.DataFrame([input_dict])
        
        # 2. Predict using the loaded model pipeline
        pred_emission = float(model.predict(df)[0])
        
        # 3. Validation Logic
        if claimed == 0:
            diff_percentage = 100.0 if pred_emission > 0 else 0.0
            dynamic_threshold = 10.0
        else:
            diff_percentage = abs(pred_emission - claimed) / claimed * 100.0
            dynamic_threshold = max(10.0, (model_mae / claimed) * 100.0)
            
        # 4. Confidence Score
        confidence_score = max(0.0, 100.0 - diff_percentage)
        
        # 5. Risk Classification System
        # Instead of fixed 10% valid/fraud:
        # 0-5%: Strong Valid
        # 5% to dynamic_threshold: Borderline
        # > dynamic_threshold: Fraud
        
        # We also enforce the > 15% rule loosely if dynamic_threshold is close to 15.
        # But per logic: Borderline ends at dynamic_threshold.
        if diff_percentage <= 5.0:
            risk_level = "Strong Valid"
            status = "Strong Valid ✅"
        elif diff_percentage <= max(15.0, dynamic_threshold):
            risk_level = "Borderline"
            status = "Borderline ⚠️"
        else:
            risk_level = "Fraud"
            status = "Fraud ❌"
            
        # 6. Anomaly Detection
        iso_flag = False
        svm_flag = False
        iso_score = 0.0
        
        if anomaly_model_if:
            iso_score = float(anomaly_model_if.decision_function(df)[0])
            iso_pred = int(anomaly_model_if.predict(df)[0])
            iso_flag = True if iso_pred == -1 else False

        if anomaly_model_svm:
            svm_pred = int(anomaly_model_svm.predict(df)[0])
            svm_flag = True if svm_pred == -1 else False

        anomaly_flag = iso_flag or svm_flag
        
        if iso_flag and svm_flag:
            anomaly_details_text = "Flagged by Both"
        elif iso_flag:
            anomaly_details_text = "Flagged by Isolation Forest"
        elif svm_flag:
            anomaly_details_text = "Flagged by One-Class SVM"
        else:
            anomaly_details_text = "Normal Pattern"

        # 7. Explanation
        explanation = generate_explanation(feature_importances)
        
        return {
            "predicted_emission": round(pred_emission, 4),
            "claimed_emission": claimed,
            "status": status,
            "difference_percentage": round(diff_percentage, 2),
            "confidence_score": round(confidence_score, 2),
            "risk_level": risk_level,
            "anomaly_score": round(iso_score, 4),
            "anomaly_flag": anomaly_flag,
            "anomaly_details_text": anomaly_details_text,
            "explanation": explanation,
            "dynamic_threshold": round(dynamic_threshold, 2)
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

# Add a route to serve the front end directly (optional)
# But since we'll likely use live-server or file load, let's keep it simple.

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
