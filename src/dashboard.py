import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import numpy as np
from rules import RulesEngine

st.set_page_config(page_title="FraudGuard AI", page_icon="🛡️", layout="wide")

st.title("🛡️ FraudGuard AI: Hybrid Detection System")
st.markdown("""
This system uses a **Hybrid Architecture** to protect against fraud:
1.  **Rules Engine (The Bouncer):** Checks hard limits (Cold Start Protection).
2.  **XGBoost Model (The Detective):** Finds hidden patterns in historical data.
""")

# Load Model
@st.cache_resource
def load_model():
    try:
        return joblib.load("models/fraud_model.joblib")
    except:
        return None

model = load_model()
rules_engine = RulesEngine()

if model:
    # --- SIDEBAR INPUTS ---
    st.sidebar.header("Transaction Inputs")
    st.sidebar.markdown("Simulate a user transaction here:")
    
    distance = st.sidebar.slider("Distance from Home (km)", 0, 2000, 10, help="How far is the user from their registered address?")
    amount = st.sidebar.slider("Amount (€)", 0, 5000, 50, help="How much money are they trying to spend?")
    hour = st.sidebar.slider("Hour (0-23)", 0, 23, 14, help="What time is it locally?")

    # --- DATA PREP ---
    is_night = 1 if 0 <= hour <= 6 else 0
    is_high_amount = 1 if amount > 1000 else 0
    interaction = is_night * amount

    input_data = pd.DataFrame({
        "distance_from_home": [distance],
        "transaction_amount": [amount],
        "transaction_hour": [hour],
        "is_night": [is_night],
        "is_high_amount": [is_high_amount],
        "interaction_night_amt": [interaction]
    })

    # --- RUN ANALYSIS ---
    if st.button("Analyze Transaction", type="primary"):
        
        # 1. Rules Engine (Layer 1)
        rule_result = rules_engine.run_checks({
            "distance_from_home": distance,
            "transaction_amount": amount,
            "transaction_hour": hour
        })

        # 2. ML Model (Layer 2)
        probability = model.predict_proba(input_data)[0][1]

        # --- DISPLAY RESULTS ---
        st.divider()
        st.subheader("🔍 Analysis Breakdown")
        
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="Risk Score (Rules)", 
                value=f"{rule_result['risk_score']} / 6",
                help="A heuristic score based on 'severity'. 0=Safe, 1-2=Caution, 3+=Block. Used for Cold Start."
            )
        
        with col2:
            st.metric(
                label="Fraud Probability (ML)", 
                value=f"{probability:.1%}",
                help="The likelihood this is fraud based on patterns from 2,000 past transactions."
            )
        
        with col3:
            # Final Decision Logic
            if rule_result["blocked"]:
                st.error("🛑 **BLOCKED**\n\n(Critical Rule Violation)")
            elif rule_result["risk_score"] >= 2:
                st.warning("⚠️ **CAUTION**\n\n(Manual Review Needed)")
            elif probability > 0.5:
                st.error("🚨 **HIGH RISK**\n\n(ML Pattern Detected)")
            else:
                st.success("✅ **APPROVED**\n\n(Looks Safe)")

        # --- EXPLAINER SECTION (The "Why") ---
        st.divider()
        col_left, col_right = st.columns([1, 1])
        
        with col_left:
            st.subheader("📝 Plain English Explanation")
            
            # Logic to generate the sentence
            explanations = []
            if rule_result["risk_score"] > 0:
                explanations.append(f"**Rules Engine:** Flagged {rule_result['reason']}.")
            
            if probability > 0.5:
                # Find top driver from input
                if interaction > 0:
                    explanations.append(f"**ML Model:** The combination of a high amount (€{amount}) at night ({hour}:00) is highly suspicious.")
                elif distance > 500:
                    explanations.append(f"**ML Model:** The distance ({distance}km) is unusual for this profile.")
                elif amount > 2000:
                     explanations.append(f"**ML Model:** The amount (€{amount}) deviates significantly from the norm.")
            else:
                explanations.append("Both systems indicate this transaction is within normal parameters.")

            for exp in explanations:
                st.write(f"- {exp}")

            st.info("""
            **Why is the percent that percent?**
            The percentage comes from **XGBoost**. It starts at a baseline (e.g. 10%) and adds/subtracts points based on features.
            See the chart on the right for the exact math.
            """)

        with col_right:
            st.subheader("� SHAP Explanation")
            
            # Get SHAP values
            if hasattr(model, "named_steps"):
                explainer_model = model.named_steps["xgb"]
            else:
                explainer_model = model
            
            explainer = shap.TreeExplainer(explainer_model)
            shap_values = explainer.shap_values(input_data)[0]
            
            # Generate dynamic explanation
            feature_names = input_data.columns
            feature_impacts = [
                (name, score, input_data[name].values[0]) 
                for name, score in zip(feature_names, shap_values)
            ]
            feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
            
            st.write(f"**Top 3 Drivers:**")
            for name, score, value in feature_impacts[:3]:
                impact_type = "↑ increased" if score > 0 else "↓ reduced"
                color = "red" if score > 0 else "green"
                clean_name = name.replace("_", " ").title()
                st.markdown(f"- :{color}[**{clean_name}**]: {impact_type} risk")
            
            # SHAP Bar Chart
            fig, ax = plt.subplots(figsize=(6, 4))
            indices = np.argsort(np.abs(shap_values))
            features = input_data.columns[indices]
            values = shap_values[indices]
            
            colors = ['#FF4B4B' if v > 0 else '#00CC96' for v in values]
            ax.barh(features, values, color=colors)
            ax.set_xlabel("Impact on Fraud Probability")
            ax.set_title("Feature Impact (SHAP)")
            plt.tight_layout()
            st.pyplot(fig)
            
            st.caption("🔴 Red = Riskier | 🟢 Green = Safer")