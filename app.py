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

# (physical_minimum, data_min_seen, data_max_seen) from the training set.
# physical_minimum rejects things that cannot physically exist
# (e.g. negative or zero water, age 0). data_min/max flag extrapolation:
# the model has never seen values outside that span, so its guess is unproven.
BOUNDS = {
    "cement":           (0, 102.0, 540.0),
    "slag":             (0,   0.0, 359.4),
    "ash":              (0,   0.0, 200.1),
    "water":            (0, 121.8, 247.0),
    "superplasticizer": (0,   0.0,  32.2),
    "coarse_agg":       (0, 801.0, 1145.0),
    "fine_agg":         (0, 594.0, 992.6),
    "age":              (1,   1.0, 365.0),
}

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
    row = []
    warnings = []
    for c in feature_columns:
        if c not in data:
            return jsonify({"error": f"Missing value for {c}."}), 400
        try:
            v = float(data[c])
        except (TypeError, ValueError):
            return jsonify({"error": f"{c} must be a number."}), 400

        phys_min, dmin, dmax = BOUNDS.get(c, (None, None, None))
        if phys_min is not None and v < phys_min:
            return jsonify({"error": f"{c} = {v} is impossible — it must be at least {phys_min}."}), 400
        if dmin is not None and (v < dmin or v > dmax):
            warnings.append(
                f"{c} = {v} is outside the range the model trained on "
                f"({dmin:g}–{dmax:g}); this prediction is an extrapolation and may not be reliable."
            )
        row.append(v)

    # sanity check on the whole mix, not just each ingredient
    mass_cols = ["cement", "slag", "ash", "water", "superplasticizer", "coarse_agg", "fine_agg"]
    total_mass = sum(row[feature_columns.index(c)] for c in mass_cols)
    if total_mass < 2000 or total_mass > 2600:
        warnings.append(
            f"Total mix mass = {total_mass:.0f} kg/m³, outside the usual 2,300–2,450 kg/m³ "
            f"for real concrete — this combination may not be physically placeable."
        )

    X = scaler.transform(pd.DataFrame([row], columns=feature_columns))
    strength = float(model.predict(X)[0])
    return jsonify({
        "strength_mpa": round(strength, 3),
        "grade": grade(strength),
        "warnings": warnings,
    })


def grade(strength):
    # NOTE: this is the model's PREDICTED MEAN strength, not the IS 456
    # characteristic strength (fck, the 5% percentile). Real M-grades run
    # lower than the mean, so treat the label as an approximation only.
    if strength >= 40:
        return "High strength (mean ≈ M40+)"
    if strength >= 20:
        return "Normal strength (mean ≈ M20–M40)"
    return "Low strength"


if __name__ == "__main__":
    app.run(debug=True, port=5000)