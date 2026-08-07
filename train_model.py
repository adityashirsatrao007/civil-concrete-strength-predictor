import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

plt.rcParams["figure.facecolor"] = "#0f2027"
plt.rcParams["axes.facecolor"] = "#14222b"
plt.rcParams["text.color"] = "#e8eef1"
plt.rcParams["axes.labelcolor"] = "#e8eef1"
plt.rcParams["xtick.color"] = "#e8eef1"
plt.rcParams["ytick.color"] = "#e8eef1"

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data", "concrete.csv")
MODEL = os.path.join(BASE, "model")
os.makedirs(MODEL, exist_ok=True)

df = pd.read_csv(DATA)
df.columns = ["cement", "slag", "ash", "water", "superplasticizer",
              "coarse_agg", "fine_agg", "age", "strength"]

X = df.drop(columns=["strength"])
y = df["strength"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODEL, "scaler.pkl"))
joblib.dump(list(X.columns), os.path.join(MODEL, "feature_columns.pkl"))

models = {
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=300, random_state=42),
}

best = None
best_score = -1
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f"[{name}] R2={r2:.4f}  MAE={mae:.2f} MPa  RMSE={rmse:.2f} MPa")
    if r2 > best_score:
        best_score = r2
        best = name

final = models[best]
joblib.dump(final, os.path.join(MODEL, "model.pkl"))

y_pred = final.predict(X_test_s)
metrics = {
    "model": best,
    "r2": float(r2_score(y_test, y_pred)),
    "mae": float(mean_absolute_error(y_test, y_pred)),
    "rmse": float(mean_squared_error(y_test, y_pred) ** 0.5),
    "samples": int(len(df)),
}
with open(os.path.join(MODEL, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("\nSaved best model:", best, "(R2=%.4f)" % metrics["r2"])
print("Model files written to:", MODEL)

STATIC = os.path.join(BASE, "static")
os.makedirs(STATIC, exist_ok=True)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, y_pred, alpha=0.5, color="#4dd0a7", s=20)
lim = [0, max(y_test.max(), y_pred.max()) + 5]
ax.plot(lim, lim, "--", color="#ff8a80", lw=1.5, label="Perfect prediction")
ax.set_xlabel("Actual strength (MPa)")
ax.set_ylabel("Predicted strength (MPa)")
ax.set_title(f"Predicted vs Actual  |  {best}  |  R\u00b2={metrics['r2']:.3f}")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(STATIC, "scatter.png"), dpi=130)
plt.close(fig)
print("Saved scatter plot ->", os.path.join(STATIC, "scatter.png"))

if hasattr(final, "feature_importances_"):
    imp = final.feature_importances_
    order = np.argsort(imp)[::-1]
    cols = list(X.columns)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([cols[i] for i in order[::-1]], imp[order[::-1]],
            color="#4dd0a7")
    ax.set_xlabel("Feature importance")
    ax.set_title(f"Feature importances  |  {best}")
    fig.tight_layout()
    fig.savefig(os.path.join(STATIC, "importance.png"), dpi=130)
    plt.close(fig)
    print("Saved importance plot ->", os.path.join(STATIC, "importance.png"))