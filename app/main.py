import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

from fastapi import Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates



MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
APP_VERSION = os.getenv("APP_VERSION", "v1")

app = FastAPI(title="Diabetes Prediction API", version=APP_VERSION)

#templates = Jinja2Templates(directory="templates")
templates = Jinja2Templates(directory="app/templates")


model = joblib.load(MODEL_PATH)

class DiabetesFeatures(BaseModel):
    Pregnancies: float = Field(..., ge=0)
    Glucose: float = Field(..., ge=0)
    BloodPressure: float = Field(..., ge=0)
    SkinThickness: float = Field(..., ge=0)
    Insulin: float = Field(..., ge=0)
    BMI: float = Field(..., ge=0)
    DiabetesPedigreeFunction: float = Field(..., ge=0)
    Age: float = Field(..., ge=0)

class VertexPredictRequest(BaseModel):
    instances: List[DiabetesFeatures]
    parameters: Optional[Dict[str, Any]] = None

@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION}

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
def predict(req: VertexPredictRequest):
    rows = pd.DataFrame([x.model_dump() for x in req.instances])
    proba = model.predict_proba(rows)[:, 1]
    pred = (proba >= 0.5).astype(int)

    
    predictions = [
    {
        "prediction": int(p),
        "probability": float(pb),
        "label": "YES" if int(p) == 1 else "NO"
    }
    for p, pb in zip(pred, proba)
]

    return {"predictions": predictions, "model_version": APP_VERSION}
