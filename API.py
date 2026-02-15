from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
import os

app = FastAPI()

# 1. ضبط مسار الموديل عشان Vercel يقدر يقراه جوه فولدر api
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "swiri_rf_model.pkl")

# تحميل الموديل
model = joblib.load(MODEL_PATH)

# تعريف شكل الداتا الخام
class RawSensorData(BaseModel):
    heart_rate_raw: List[float]
    accelerometer_raw: List[float]

@app.post("/predict")
async def process_and_predict(data: RawSensorData):
    hr_array = np.array(data.heart_rate_raw)
    acc_array = np.array(data.accelerometer_raw)
    
    # حساب الخصائص
    hr_mean = np.mean(hr_array)
    hr_gradient = hr_array[-1] - hr_array[0] 
    acc_mean = np.mean(acc_array)
    acc_variance = np.var(acc_array)
    
    # التوقع
    input_features = np.array([[hr_mean, hr_gradient, acc_mean, acc_variance]])
    prediction_result = int(model.predict(input_features)[0])
    probabilities = model.predict_proba(input_features)[0]
    confidence = round(max(probabilities) * 100, 2)
    
    labels = {0: "NORMAL", 1: "PLAYING", 2: "DANGER"}
    status = labels.get(prediction_result, "UNKNOWN")
    
    # الرد
    return {
        "prediction_code": prediction_result,
        "confidence_percentage": confidence,
        "status_label": status,
        "calculated_features": {
            "hr_mean": round(hr_mean, 2),
            "hr_gradient": round(hr_gradient, 2),
            "acc_mean": round(acc_mean, 2),
            "acc_variance": round(acc_variance, 2)
        }
    }

# مسار أساسي للتأكد إن الـ API شغال
@app.get("/")
def read_root():
    return {"message": "SWIRI AI API is running on Vercel!"}
