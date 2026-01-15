import pandas as pd
import numpy as np
import os

np.random.seed(42)

def generate_transactions(n=2000):
    print(f"Generating {n} transactions with 'Rich Safe People' & Interactions...")

    distances = []
    amounts = []
    hours = []
    is_fraud = []

    for _ in range(n):
        # 1. Decide Class (15% Fraud for better learning)
        fraud = np.random.choice([0, 1], p=[0.85, 0.15])
        is_fraud.append(fraud)

        if fraud == 1:
            # === FRAUD PROFILES (3 Types) ===
            fraud_type = np.random.choice([1, 2, 3], p=[0.4, 0.3, 0.3])
            
            if fraud_type == 1:
                # TYPE 1: Night + High Amount (Classic)
                dist = np.random.normal(300, 100)
                amt = np.random.normal(2500, 500)
                hr = np.random.randint(0, 5)
                
            elif fraud_type == 2:
                # TYPE 2: Extreme Distance (Card used in another country)
                dist = np.random.normal(800, 150)  # Very far!
                amt = np.random.normal(500, 200)   # Medium amount
                hr = np.random.randint(8, 20)      # Normal hours
                
            else:
                # TYPE 3: Extreme Amount (Account draining)
                dist = np.random.normal(50, 30)    # Could be nearby
                amt = np.random.normal(4000, 500)  # Very high!
                hr = np.random.randint(10, 18)     # Normal hours
            
        else:
            # === SAFE PROFILE ===
            profile_type = np.random.choice([1, 2, 3], p=[0.6, 0.25, 0.15])
            
            if profile_type == 1:
                # Normal Person: Low spend, close, daytime
                dist = np.random.normal(5, 3)
                amt = np.random.normal(50, 20)
                hr = np.random.randint(8, 22)
                
            elif profile_type == 2:
                # Rich Person: High spend, close, daytime
                dist = np.random.normal(15, 10)
                amt = np.random.normal(1500, 300)
                hr = np.random.randint(10, 18)
                
            else:
                # Traveler: Medium distance, low spend, daytime
                dist = np.random.normal(150, 50)
                amt = np.random.normal(100, 50)
                hr = np.random.randint(8, 20)

        # Cleanup negatives
        distances.append(max(0, dist))
        amounts.append(max(0, amt))
        hours.append(hr)

    df = pd.DataFrame({
        "distance_from_home": distances,
        "transaction_amount": amounts,
        "transaction_hour": hours,
        "is_fraud": is_fraud
    })

    # === FEATURE ENGINEERING ===
    df["is_night"] = df["transaction_hour"].apply(lambda x: 1 if 0 <= x <= 6 else 0)
    df["is_high_amount"] = df["transaction_amount"].apply(lambda x: 1 if x > 1000 else 0)
    
    # INTERACTION: The "Combo" Feature
    df["interaction_night_amt"] = df["is_night"] * df["transaction_amount"]

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    print("✅ Balanced Data Generated.")

if __name__ == "__main__":
    generate_transactions()