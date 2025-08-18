from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model at startup
try:
    model = joblib.load("model.pkl")
except Exception as e:
    raise RuntimeError(f"Failed to load model: {str(e)}")

app = FastAPI(title="House Price Prediction API", description="Predict house prices using ML model")

# Input schema
class HouseFeatures(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int

class PredictionOutput(BaseModel):
    prediction: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "House Price Prediction API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(features: HouseFeatures):
    try:
        # Debug: print incoming data
        print("Received input:", features.dict())

        # Convert input to numpy
        data = np.array([[features.area, features.bedrooms, features.bathrooms]])
        
        # Prediction
        prediction = model.predict(data)[0]

        return PredictionOutput(prediction=float(prediction))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.get("/model-info")
def model_info():
    return {
        "model_type": "LinearRegression",
        "problem_type": "Regression",
        "features": ["area", "bedrooms", "bathrooms"],
        "target": "price"
    }
