# agents.py
import os
import pandas as pd
from sklearn.ensemble import IsolationForest
from dotenv import load_dotenv
load_dotenv()

from backend.adapter_inference import run_with_adapter, DEVICE

# paths where adapters are stored
ADAPTER_BASE = os.path.join(os.getcwd(), "adapters")  # adapters/portfolio_lora, adapters/narrative_lora

class PortfolioAgent:
    def __init__(self):
        self.adapter_dir = os.path.join(ADAPTER_BASE, "portfolio_lora")
        self.use_adapter = os.path.isdir(self.adapter_dir)

    def run(self, portfolio_amount, risk_tolerance, user_meta=None):
        if self.use_adapter:
            prompt = (f"CONTEXT: current_savings={portfolio_amount}, risk_tolerance={risk_tolerance}\n"
                      "TASK: produce a concise projection summary (one paragraph) and 2 actionable recommendations.\nASSISTANT:")
            try:
                return run_with_adapter(self.adapter_dir, prompt)
            except Exception as e:
                # fallback to simple rule-based projection
                pass

        # Fallback: simple Monte Carlo style summary (deterministic)
        import numpy as np
        sims = np.random.normal(loc=0.08 * risk_tolerance, scale=0.15, size=1000)
        future_value = portfolio_amount * np.prod(1 + sims / 100)
        return f"(fallback) Projected portfolio value: ₹{future_value:,.0f}. Consider increasing contributions."

class NarrativeAgent:
    def __init__(self):
        self.adapter_dir = os.path.join(ADAPTER_BASE, "narrative_lora")
        self.use_adapter = os.path.isdir(self.adapter_dir)

    def run(self, projection_text, persona=""):
        if self.use_adapter:
            prompt = f"CONTEXT: {projection_text}\nTASK: craft an empathetic future-self narrative for persona: {persona}\nASSISTANT:"
            try:
                return run_with_adapter(self.adapter_dir, prompt)
            except Exception:
                pass
        # fallback template
        return f"(fallback) Imagine your future self celebrating the outcomes: {projection_text} — consider this as a snapshot of your possible future."

class FraudDetectionAgent:
    def __init__(self):
        # classical detection; in production use pre-trained model persisted on disk
        self.model = IsolationForest(contamination=0.01)

    def run(self, transactions: pd.DataFrame):
        if transactions is None or transactions.empty:
            return "No transactions available."
        if 'Transaction_Amount' not in transactions.columns:
            return "Transaction_Amount column missing."
        amounts = transactions[['Transaction_Amount']].fillna(0).values
        # Fit simple model (for prototype). For production, persist model.
        try:
            self.model.fit(amounts)
            preds = self.model.predict(amounts)
            anomalies = int((preds == -1).sum())
            return f"Detected {anomalies} suspicious transactions."
        except Exception as e:
            return f"Error running fraud detection: {e}"
