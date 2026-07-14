"""
dashboard_utils.py
Generates the 3 dashboard charts (crop distribution, feature importance,
correlation heatmap) on the fly as base64 strings so they can be embedded
directly into the HTML page (no static image files needed).
"""

import os
import io
import base64
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "crop_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def crop_distribution_chart():
    df = pd.read_csv(DATA_PATH)
    fig, ax = plt.subplots(figsize=(10, 5))
    counts = df["label"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="crest", legend=False, ax=ax)
    ax.set_title("Crop Distribution in Dataset")
    ax.set_ylabel("Sample Count")
    plt.xticks(rotation=90)
    plt.tight_layout()
    return _fig_to_base64(fig)


def feature_importance_chart():
    model = joblib.load(os.path.join(MODEL_DIR, "crop_model.pkl"))
    importances = model.feature_importances_
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=importances, y=FEATURES, hue=FEATURES, palette="viridis", legend=False, ax=ax)
    ax.set_title("Feature Importance (Random Forest)")
    plt.tight_layout()
    return _fig_to_base64(fig)


def correlation_heatmap():
    df = pd.read_csv(DATA_PATH)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(df[FEATURES].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    return _fig_to_base64(fig)
