# 🛡️ FraudGuard AI: Hybrid Fraud Detection System

**A production-grade "Cold Start" fraud detection engine that combines Heuristic Rules with Explainable Machine Learning.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](YOUR_STREAMLIT_LINK_HERE)

## 📌 Project Overview
In banking, new users present a **"Cold Start"** problem: we have no history to judge their behavior.
**FraudGuard AI** solves this using a Stateless Hybrid Architecture:
1.  **Layer 1 (Rules Engine):** Instantly blocks "impossible" transactions (e.g., €5,000 at 3 AM) to save compute costs.
2.  **Layer 2 (XGBoost):** Analyzes complex statistical patterns (e.g., correlations between Time and Amount) for subtle fraud.
3.  **Explainability:** Uses **SHAP** values to generate human-readable explanations for *why* a transaction was flagged.

## 🏗️ Architecture
![Architecture](https://via.placeholder.com/800x400?text=Rules+Engine+-->+XGBoost+Model+-->+SHAP+Explainer)

* **Input:** Transaction Data (Amount, Time, Distance)
* **Feature Engineering:** Interaction Features (Amount × Night), Time-Cyclical encoding.
* **Model:** XGBoost Classifier (Trained on Synthetic Data with SMOTE).
* **Interface:** Streamlit Dashboard (Frontend) + FastAPI (Backend Logic).

## 🚀 How to Run Locally

### 1. Clone the Repo
```bash
git clone [https://github.com/YOUR_USERNAME/FraudGuard-AI.git](https://github.com/YOUR_USERNAME/FraudGuard-AI.git)
cd FraudGuard-AI