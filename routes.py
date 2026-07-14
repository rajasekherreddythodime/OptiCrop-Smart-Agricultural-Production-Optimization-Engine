"""
routes.py
Main Flask application for OptiCrop.
Run with: python app/routes.py   (from project root)
"""

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from flask import Flask, render_template, request
from predictor import recommend_crop, check_suitability, FEATURES, CROP_STATS
from dashboard_utils import crop_distribution_chart, feature_importance_chart, correlation_heatmap

app = Flask(__name__)

CROP_LIST = sorted(CROP_STATS.index.tolist())


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/recommend", methods=["GET", "POST"])
def recommend():
    result = None
    if request.method == "POST":
        try:
            inputs = {f: float(request.form[f]) for f in FEATURES}
            top_crop, confidence, top5 = recommend_crop(inputs)
            result = {"top_crop": top_crop, "confidence": confidence, "top5": top5, "inputs": inputs}
        except Exception as e:
            result = {"error": str(e)}
    return render_template("recommend.html", result=result, features=FEATURES)


@app.route("/suitability", methods=["GET", "POST"])
def suitability():
    result = None
    if request.method == "POST":
        try:
            crop = request.form["crop"]
            inputs = {f: float(request.form[f]) for f in FEATURES}
            verdict, explanation = check_suitability(crop, inputs)
            result = {"crop": crop, "verdict": verdict, "explanation": explanation}
        except Exception as e:
            result = {"error": str(e)}
    return render_template("suitability.html", result=result, features=FEATURES, crops=CROP_LIST)


@app.route("/dashboard")
def dashboard():
    charts = {
        "distribution": crop_distribution_chart(),
        "importance": feature_importance_chart(),
        "correlation": correlation_heatmap(),
    }
    return render_template("dashboard.html", charts=charts)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
