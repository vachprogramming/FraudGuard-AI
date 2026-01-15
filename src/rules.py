class RulesEngine:
    def run_checks(self, transaction):
        """
        Scoring System:
        0 = Normal
        1 = Elevated
        2 = Extreme
        
        Total Score:
        3+ = CRITICAL (Block)
        2  = CAUTION (Review)
        0-1 = PASS (Check ML)
        """
        distance = transaction["distance_from_home"]
        amount = transaction["transaction_amount"]
        hour = transaction["transaction_hour"]

        # === STEP 1: CLASSIFY SIGNALS ===
        
        # Distance Score
        if distance > 1000: dist_score = 2
        elif distance > 100: dist_score = 1
        else: dist_score = 0
            
        # Amount Score
        if amount > 2000: amt_score = 2
        elif amount > 200: amt_score = 1
        else: amt_score = 0
            
        # Time Score (Night is risky)
        if 0 <= hour <= 5: time_score = 1
        else: time_score = 0

        # === STEP 2: CALCULATE TOTAL ===
        
        total_score = dist_score + amt_score + time_score
        reasons = []

        if dist_score == 2: reasons.append("Extreme Distance")
        if amt_score == 2: reasons.append("Extreme Amount")
        if time_score == 1: reasons.append("High Risk Hour")

        result = {
            "blocked": False,
            "risk_score": total_score,
            "reason": None
        }

        # === STEP 3: DECISION ===
        
        if total_score >= 3:
            result["blocked"] = True
            result["reason"] = f"CRITICAL RISK: {', '.join(reasons)}"
        elif total_score == 2:
            result["blocked"] = False 
            result["reason"] = f"Elevated Risk: {', '.join(reasons)}"
            
        return result