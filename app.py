from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from src.preprocess import extract_features

app = FastAPI()
model = joblib.load("models/scratch_model.pkl")

class SensorData(BaseModel):
    # 2초 치 센서 데이터 리스트
    data: list # [{'acc_x':..., 'acc_y':..., ...}, ...]

@app.post("/predict")
def predict_scratch(sensor: SensorData):
    df = pd.DataFrame(sensor.data)
    features = extract_features(df)
    features_df = pd.DataFrame([features])
    
    # 긁음 확률 및 클래스 예측
    prediction = model.predict(features_df)[0]
    probabilities = model.predict_proba(features_df)[0]
    scratch_prob = probabilities[1] if len(probabilities) > 1 else 0.0
    
    return {
        "is_scratch": prediction == 'scratch',
        "probability": float(scratch_prob)
    }