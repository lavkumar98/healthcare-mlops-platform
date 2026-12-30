from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import json

app = FastAPI(
    title="Healthcare Provider Quality Prediction API"
)
@app.get("/health")
def health_check():
    return {"status": "healthy"}
# Load trained model
model = joblib.load("data/processed/model.pkl")

# Load training feature columns
with open("data/processed/feature_columns.json") as f:
    feature_columns = json.load(f)


# Define API input structure
class ProviderInput(BaseModel):
    specialty: str
    experience_years: int = Field(ge=1, le=35)
    patient_visits: int = Field(ge=100, le=1999)
    satisfaction_score: float = Field(ge=2.5, le=5.0)
    treatment_success_rate: float = Field(ge=60, le=99)
    readmission_rate: float = Field(ge=1, le=20)


@app.get("/")
def home():
    return {
        "message": "Healthcare Provider Quality API is running"
    }


@app.post("/predict")
def predict(provider: ProviderInput):

    input_df = pd.DataFrame([provider.dict()])

    # Convert specialty into numerical columns
    input_df = pd.get_dummies(
        input_df,
        columns=["specialty"]
    )

    # Match the exact columns used during training
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction = model.predict(input_df)[0]

    return {
        "predicted_quality_score": round(float(prediction), 2)
    }