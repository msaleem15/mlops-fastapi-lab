from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()
model = joblib.load("model.pkl")
class_names = ["setosa", "versicolor", "virginica"]


class Features(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {"message": "API is running. Go to /docs to test."}


@app.post("/predict")
def predict(data: Features):
    row = [[data.sepal_length, data.sepal_width,
            data.petal_length, data.petal_width]]
    pred = model.predict(row)[0]
    return {"prediction": class_names[pred]}