from fastapi import FastAPI
import joblib  # or mlflow.pyfunc for MLflow models
import pandas as pd
from pydantic import BaseModel

app = FastAPI()
model = None

@app.on_event("startup")
def load_model():
    global model
    model = joblib.load("./model_dir/model.pkl")  # Adjust path/format

class PredictionInput(BaseModel):
    feature1: float
    feature2: float  # Match your model's input schema

@app.post("/predict")
def predict(data: PredictionInput):
    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)[0]
    return {"prediction": prediction}

