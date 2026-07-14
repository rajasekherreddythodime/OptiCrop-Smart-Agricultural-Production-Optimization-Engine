"""
predictor.py
Loads saved model artifacts and provides two functions used by the Flask app:
  - recommend_crop(inputs) -> (top_crop, confidence, top5_list)
  - check_suitability(crop, inputs) -> (verdict, explanation)
"""

import os
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_PATH = os.path.join(BASE_DIR, "data", "crop_data.csv")

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

model = joblib.load(os.path.join(MODEL_DIR, "crop_model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
le = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
df = pd.read_csv(DATA_PATH)

# Precompute typical (mean/std) range per crop for the suitability checker
CROP_STATS = df.groupby("label")[FEATURES].agg(["mean", "std"])


def recommend_crop(inputs: dict):
    """inputs: dict with keys N,P,K,temperature,humidity,ph,rainfall"""
    X = np.array([[inputs[f] for f in FEATURES]])
    X_scaled = scaler.transform(X)

    probs = model.predict_proba(X_scaled)[0]
    top_idx = np.argsort(probs)[::-1][:5]
    top5 = [(le.inverse_transform([i])[0], round(float(probs[i]) * 100, 2)) for i in top_idx]

    top_crop, confidence = top5[0]
    return top_crop, confidence, top5


def check_suitability(crop: str, inputs: dict):
    """Compares user inputs against the typical range (mean +/- 1.5*std) for the chosen crop."""
    if crop not in CROP_STATS.index:
        return "Unknown crop", ["Crop not found in database."]

    issues = []
    for f in FEATURES:
        mean = CROP_STATS.loc[crop, (f, "mean")]
        std = CROP_STATS.loc[crop, (f, "std")] or 1e-6
        value = inputs[f]
        lower, upper = mean - 1.5 * std, mean + 1.5 * std
        if value < lower:
            issues.append(f"{f} is too LOW ({value}) — ideal range ~{lower:.1f} to {upper:.1f}")
        elif value > upper:
            issues.append(f"{f} is too HIGH ({value}) — ideal range ~{lower:.1f} to {upper:.1f}")

    verdict = "Suitable" if len(issues) == 0 else "Not Suitable"
    if not issues:
        issues = ["All input parameters fall within the ideal range for this crop."]
    return verdict, issues
