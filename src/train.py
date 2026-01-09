import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_model():
    print("🚀 Starting Training...")

    # 1. Load the Data
    # We read the CSV we created in Phase 1
    try:
        df = pd.read_csv("data/transactions.csv")
    except FileNotFoundError:
        print("❌ Error: data/transactions.csv not found. Run generate_data.py first!")
        return

    # 2. Separate Features (X) and Target (y)
    # X = The Clues (Everything EXCEPT 'is_fraud')
    # y = The Answer (ONLY 'is_fraud')
    X = df.drop("is_fraud", axis=1)
    y = df["is_fraud"]

    # 3. Split into Training and Testing
    # We hide 20% of the data (test_size=0.2) to check if the model actually learned
    # or just memorized the answers.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 4. Initialize the Model (The Brain)
    # RandomForest is perfect for tabular data. It uses many "Decision Trees" to vote.
    model = RandomForestClassifier(n_estimators=100, random_state=42)

    # 5. Train (The Learning)
    # This is the magic line. The model looks at X_train and y_train and figures out the rules.
    print("🧠 Training in progress...")
    model.fit(X_train, y_train)

    # 6. Evaluate (The Exam)
    # We ask the model to predict the hidden 20% (X_test)
    y_pred = model.predict(X_test)

    # Calculate scores
    print("\n📊 Evaluation Results:")
    print(classification_report(y_test, y_pred))

    # 7. Save the Model
    # We "dump" the trained model to a file so our API can use it later.
    joblib.dump(model, "models/fraud_model.joblib")
    print("✅ Model saved to models/fraud_model.joblib")

if __name__ == "__main__":
    train_model()