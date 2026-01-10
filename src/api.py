from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

# Initialize the App
# This creates the web server object.
app = FastAPI(title="Fraud Detection API", version="1.0")

# Load the Model (The "Brain")
# We load it ONCE when the server starts. We don't want to load it for every request (too slow)
try:
    model = joblib.load("models/fraud_model.joblib")
    print("✅ Model loaded successfully.")
except FileNotFoundError:
    print("❌ Error: Model file not found. Run train.py first.")
    model = None

# Define the Data Structure (The "Contract")
# Pydantic ensures the user sends the RIGHT data.
# If they send "distance": "very far" (string), the API will reject it automatically.
class Transaction(BaseModel):
    distance_from_home: float
    transaction_amount: float
    transaction_hour: int

# Define the Output Structure
# It's good practice to define what we promise to return.
class PredictionResult(BaseModel):
    is_fraud: bool
    probability: float
    risk_level: str

# The Endpoint (The "Door")
# This is where the outside world talks to us.
@app.post("/predict", response_model=PredictionResult)
def predict_transaction(transaction: Transaction):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # Convert incoming JSON to a Pandas DataFrame (because our model expects a DataFrame)
    # We use [ ] because DataFrame expects a list of rows.
    data = pd.DataFrame([{
        "distance_from_home": transaction.distance_from_home,
        "transaction_amount": transaction.transaction_amount,
        "transaction_hour": transaction.transaction_hour
    }])

    # Make the Prediction
    # predict() returns [0] or [1]
    # predict_proba() returns probabilities like [[0.95, 0.05]] (95% safe, 5% fraud)
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1] # Get the probability of Class 1 (Fraud)

    # Determine Risk Levels
    risk = "Low"
    if probability > 0.8:
        risk = "Critical"
    elif probability > 0.5:
        risk = "High"

    # Return the result (FastAPI converts this to JSON automatically)
    return {
        "is_fraud": bool(prediction), # Convert numpy.bool to python bool
        "probability": round(probability, 4),
        "risk_level": risk
    }

# Health Check
@app.get("/health")
def health_check():
    return {"status": "running", "model_loaded": model is not None}