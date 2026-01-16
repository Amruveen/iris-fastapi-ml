from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np

# Load model
model = joblib.load("model.pkl")

app = FastAPI(
    title="Iris Classification API",
    description="FastAPI application for Iris flower species prediction",
    version="1.0.0"
)

class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

    model_config = {
        "json_schema_extra": {
            "example": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2
            }
        }
    }

class PredictionOutput(BaseModel):
    prediction: str
    confidence: float

@app.get("/")
def health_check():
    return {"status": "healthy", "message": "ML Model API is running"}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]])

        pred_idx = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        class_map = {
            0: "setosa",
            1: "versicolor",
            2: "virginica"
        }

        return PredictionOutput(
            prediction=class_map[pred_idx],
            confidence=float(max(probabilities))
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    return {
        "model_type": "Logistic Regression",
        "problem_type": "Classification",
        "features": [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width"
        ],
        "classes": ["setosa", "versicolor", "virginica"]
    }
