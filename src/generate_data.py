import pandas as pd
import numpy as np
import os

# Setting seed for reproducibility (so we get the same random numbers every time)
np.random.seed(42)

def generate_transactions(n=1000):
    print(f"Generating {n} transactions...")

    # 1. Generating Random "Normal" Data
    # Distance: mostly short (0-50km)
    distances = np.random.uniform(0, 50, n)
    # Amount: mostly small (0-100 EUR)
    amounts = np.random.uniform(0, 100, n)
    # Hour: 0 to 23
    hours = np.random.randint(0, 24, n)

    # 2. Introducing Fraud (5% of data)
    # 0 = Safe, 1 = Fraud
    is_fraud = np.random.choice([0, 1], size=n, p=[0.95, 0.05])

    # 3. Creating the Fraud Pattern (The "Clue" for the AI)
    # Fraudsters spend MORE (200-1000 EUR) and are FARTHER away (50-100km)
    for i in range(n):
        if is_fraud[i] == 1:
            distances[i] = np.random.uniform(50, 100)
            amounts[i] = np.random.uniform(200, 1000)

    # 4. Creating the DataFrame (Table)
    df = pd.DataFrame({
        "distance_from_home": distances,
        "transaction_amount": amounts,
        "transaction_hour": hours,
        "is_fraud": is_fraud
    })

    # 5. Saving to CSV
    os.makedirs("data", exist_ok=True)
    file_path = "data/transactions.csv"
    df.to_csv(file_path, index=False)
    
    print(f"✅ Success! Data saved to {file_path}")
    print(f"   Total Rows: {len(df)}")
    print(f"   Fraud Cases: {df['is_fraud'].sum()}")

if __name__ == "__main__":
    generate_transactions()