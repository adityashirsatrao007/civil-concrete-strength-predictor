import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html", feature_columns=feature_columns, metrics=metrics)


@app.route("/insights")
def insights():
    return render_template("insights.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    try:
        row = [float(data[c]) for c in feature_columns]
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "All numeric feature values are required."}), 400

    X = scaler.transform(pd.DataFrame([row], columns=feature_columns))
    strength = float(model.predict(X)[0])
    return jsonify({"strength_mpa": round(strength, 3), "grade": grade(strength)})


def grade(strength):
    if strength >= 40:
        return "High strength concrete (M40+)"
    if strength >= 20:
        return "Normal strength (M20 - M40)"
    return "Low strength"


if __name__ == "__main__":
    app.run(debug=True, port=5000)