import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
import joblib

def train_model_advanced():
    print("🚀 Starting Professional Training Pipeline...")

    # 1. Load Data
    try:
        df = pd.read_csv("data/transactions.csv")
    except FileNotFoundError:
        print("❌ Error: data/transactions.csv not found.")
        return

    X = df.drop("is_fraud", axis=1)
    y = df["is_fraud"]

    # 2. Stratified Split (Crucial for Imbalanced Data)
    # This ensures we have the same % of fraud in train and test sets.
    # A beginner would use a random split and might end up with NO fraud in the test set.
    print("✂️  Splitting data (Stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Define the Pipeline (The Engineering Part)
    # Instead of running steps manually, we bundle them.
    # Step A: SMOTE (Fix imbalance by creating synthetic fraud examples)
    # Step B: XGBoost (The Model)
    # scale_pos_weight: Tells XGBoost to pay more attention to the minority class (Fraud)
    model_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('xgb', XGBClassifier(eval_metric='logloss', scale_pos_weight=10, use_label_encoder=False))
    ])

    # 4. Train
    print("🧠 Training XGBoost with SMOTE...")
    model_pipeline.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = model_pipeline.predict(X_test)
    
    print("\n📊 Advanced Evaluation:")
    print(confusion_matrix(y_test, y_pred))
    print("\n")
    print(classification_report(y_test, y_pred))

    # 6. Save
    joblib.dump(model_pipeline, "models/fraud_model.joblib")
    print("✅ High-Performance Model saved to models/fraud_model.joblib")

if __name__ == "__main__":
    train_model_advanced()