"""
model.py
Trains a Random Forest classifier on the crop dataset, evaluates it,
and saves the model + scaler + label encoder + evaluation plots.
Run from project root: python src/model.py
"""

import sys, os
sys.path.append(os.path.dirname(__file__))

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from preprocessing import load_data, split_and_scale, FEATURES

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "crop_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def train():
    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test, scaler, le = split_and_scale(df)

    model = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc*100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=False, cmap="Greens", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"Confusion Matrix (Accuracy: {acc*100:.1f}%)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"))
    plt.close()

    # Feature importance plot
    importances = model.feature_importances_
    plt.figure(figsize=(8, 5))
    sns.barplot(x=importances, y=FEATURES, palette="viridis")
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "feature_importance.png"))
    plt.close()

    # Save artifacts
    joblib.dump(model, os.path.join(MODEL_DIR, "crop_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(le, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print("\nSaved: crop_model.pkl, scaler.pkl, label_encoder.pkl, confusion_matrix.png, feature_importance.png")

    return acc


if __name__ == "__main__":
    train()
