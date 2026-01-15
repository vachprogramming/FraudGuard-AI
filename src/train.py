import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from xgboost import XGBClassifier
import joblib

def train_model():
    print("🚀 Starting Training Pipeline...")

    # 1. Load Data
    try:
        df = pd.read_csv("data/transactions.csv")
    except FileNotFoundError:
        print("❌ Error: data/transactions.csv not found.")
        return

    X = df.drop("is_fraud", axis=1)
    y = df["is_fraud"]

    # 2. Stratified Split
    print("✂️  Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Pipeline (SMOTE + XGBoost)
    model_pipeline = Pipeline([
        ('smote', SMOTE(random_state=42)),
        ('xgb', XGBClassifier(eval_metric='logloss', scale_pos_weight=1, use_label_encoder=False))
    ])

    # 4. Train
    print("🧠 Training XGBoost with SMOTE...")
    model_pipeline.fit(X_train, y_train)

    # 5. Evaluate
    y_pred = model_pipeline.predict(X_test)
    
    print("\n📊 Evaluation Results:")
    print(confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    # 6. Save
    joblib.dump(model_pipeline, "models/fraud_model.joblib")
    print("✅ Model saved to models/fraud_model.joblib")

if __name__ == "__main__":
    train_model()