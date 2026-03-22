import os
import pandas as pd
import numpy as np
import joblib

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .feature_engineering import feature_engineering_pipeline


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


model = load_model()


app = FastAPI(
    title="Cancer Mortality Prediction API",
    description="Predict cancer mortality rate using a trained machine learning model",
    version="1.0.0"
)


class InputData(BaseModel):
    avganncount: float
    avgdeathsperyear: float
    incidencerate: float
    medincome: float
    popest2015: float
    povertypercent: float
    studypercap: float
    binnedinc: str
    medianage: float
    medianagemale: float
    medianagefemale: float
    geography: str
    percentmarried: float
    pctnohs18_24: float
    pcths18_24: float
    pctsomecol18_24: float
    pctbachdeg18_24: float
    pcths25_over: float
    pctbachdeg25_over: float
    pctemployed16_over: float
    pctunemployed16_over: float
    pctprivatecoverage: float
    pctprivatecoveragealone: float
    pctempprivcoverage: float
    pctpubliccoverage: float
    pctpubliccoveragealone: float
    pctwhite: float
    pctblack: float
    pctasian: float
    pctotherrace: float
    pctmarriedhouseholds: float
    birthrate: float


def align_features(model, df):
    expected_cols = model.named_steps["preprocessor"].feature_names_in_

    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0

    return df[expected_cols]


@app.get("/")
def home():
    return {"message": "API is running"}


@app.get("/health")
def health_check():
    return {"status": "OK", "model_loaded": True}


@app.post("/predict")
def predict(data: InputData):
    try:
        df = pd.DataFrame([data.dict()])

        # ensure numeric consistency when input comes from JSON
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except:
                pass

        df = feature_engineering_pipeline(df)
        df = align_features(model, df)

        preds = model.predict(df)
        preds = np.clip(preds, -1e6, 1e6)

        return {"prediction": round(float(preds[0]), 2)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))