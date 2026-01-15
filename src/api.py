from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from src.rules import RulesEngine

app = FastAPI()

# Load Resources
try:
    model = joblib.load("models/fraud_model.joblib")
except:
    model = None

rules_engine = RulesEngine()

class Transaction(BaseModel):
    distance_from_home: float
    transaction_amount: float
    transaction_hour: int

@app.post("/predict")
def predict(transaction: Transaction):
    # 1. Prepare Data
    tx_data = {
        "distance_from_home": transaction.distance_from_home,
        "transaction_amount": transaction.transaction_amount,
        "transaction_hour": transaction.transaction_hour
    }

    # 2. Rules Engine Check
    rule_result = rules_engine.run_checks(tx_data)
    
    # If Critical (Score 3+), BLOCK
    if rule_result["blocked"]:
        return {
            "is_fraud": True,
            "risk_level": "Critical",
            "source": "Rules Engine",
            "reason": rule_result["reason"]
        }

    # 3. Feature Engineering for AI
    df = pd.DataFrame([tx_data])
    df["is_night"] = df["transaction_hour"].apply(lambda x: 1 if 0 <= x <= 6 else 0)
    df["is_high_amount"] = df["transaction_amount"].apply(lambda x: 1 if x > 1000 else 0)
    df["interaction_night_amt"] = df["is_night"] * df["transaction_amount"]

    # 4. ML Prediction
    if model:
        probability = model.predict_proba(df)[0][1]
        is_fraud_ml = probability > 0.5
    else:
        probability = 0.0
        is_fraud_ml = False

    # 5. Hybrid Decision (Combine Rules Warning + ML)
    risk_level = "High" if probability > 0.8 else "Low"
    reason = "ML Probability: " + str(round(probability, 2))

    # If Rules said "Caution" (Score 2), override Risk Level
    if rule_result["risk_score"] >= 2:
        risk_level = "Caution" 
        reason = f"{rule_result['reason']} (ML Score: {round(probability, 2)})"

    return {
        "is_fraud": bool(is_fraud_ml),
        "risk_level": risk_level,
        "source": "Hybrid System",
        "probability": round(probability, 4),
        "reason": reason
    }