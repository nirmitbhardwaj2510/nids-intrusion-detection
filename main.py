from fastapi import FastAPI
from schemas import TrafficInput
from predicator import *
from prediction import predict

app = FastAPI(
    title="Network Intrusion Detection API"
)

@app.get("/")
def home():
    return {"message": "NIDS API Running"}

@app.post("/predict")
def predict_intrusion(data: TrafficInput):

    result = predict(data)

    return result