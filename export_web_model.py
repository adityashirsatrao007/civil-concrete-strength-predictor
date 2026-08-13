import os
import json
import joblib
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE, "model", "model.pkl"))
scaler = joblib.load(os.path.join(BASE, "model", "scaler.pkl"))
cols = joblib.load(os.path.join(BASE, "model", "feature_columns.pkl"))

trees = []
for est in model.estimators_:
    t = est[0].tree_
    thr = np.copy(t.threshold)
    thr[np.isnan(thr)] = 0.0
    trees.append({
        "cl": t.children_left.tolist(),
        "cr": t.children_right.tolist(),
        "f": t.feature.tolist(),
        "th": thr.tolist(),
        "v": t.value[:, 0, 0].tolist(),
    })

data = {
    "features": cols,
    "mean": np.where(np.isnan(scaler.mean_), 0.0, scaler.mean_).tolist(),
    "scale": np.where(np.isnan(scaler.scale_), 1.0, scaler.scale_).tolist(),
    "learning_rate": float(model.learning_rate),
    "init": float(np.asarray(model.init_.constant_).ravel()[0]),
    "trees": trees,
}

out = os.path.join(BASE, "web")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "model.json"), "w") as f:
    json.dump(data, f, separators=(",", ":"))

import shutil
for img in ("scatter.png", "importance.png"):
    shutil.copy(os.path.join(BASE, "static", img), os.path.join(out, img))

print("exported:", out + "/model.json")
print("trees:", len(trees), "| features:", cols, "| lr:", data["learning_rate"], "| init:", data["init"])