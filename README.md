# iris-fastapi-ml

%%writefile README.md
# Iris Classification FastAPI

## Problem
Predict Iris flower species using machine learning.

## Model
Logistic Regression trained on sklearn Iris dataset.

## API Endpoints
- GET / → Health check
- POST /predict → Prediction
- GET /model-info → Model metadata

## Example Request
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
