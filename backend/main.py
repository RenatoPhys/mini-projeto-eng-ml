from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import os

app = FastAPI()

# Permite requisições do frontend local
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Carrega o modelo ao iniciar o servidor
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")
model = joblib.load(MODEL_PATH)

CLASS_NAMES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.post("/predict")
def predict(features: IrisFeatures):
    X = np.array([[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]])

    probabilities = model.predict_proba(X)[0]
    predicted_class = CLASS_NAMES[probabilities.argmax()]

    return {
        "predicted_class": predicted_class,
        "probabilities": {
            name: round(float(prob), 4)
            for name, prob in zip(CLASS_NAMES, probabilities)
        },
    }
