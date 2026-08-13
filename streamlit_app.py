import os
import json
import joblib
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")

model = joblib.load(os.path.join(MODEL_DIR, "model.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
COLS = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
metrics = json.load(open(os.path.join(MODEL_DIR, "metrics.json")))

st.set_page_config(page_title="Concrete Strength Predictor", layout="wide")
st.title("Concrete Compressive Strength Predictor")
st.caption(
    f"ML demo for civil engineering · {metrics['model']} · "
    f"R² = {metrics['r2']:.3f} · MAE = {metrics['mae']:.2f} MPa · "
    f"{metrics['samples']} lab-tested samples"
)

c1, c2 = st.columns(2)
with c1:
    cement = st.slider("Cement (kg/m³)", 102.0, 540.0, 270.0, 0.5)
    slag = st.slider("Blast Furnace Slag (kg/m³)", 0.0, 360.0, 73.0, 0.5)
    ash = st.slider("Fly Ash (kg/m³)", 0.0, 200.0, 54.0, 0.5)
    water = st.slider("Water (kg/m³)", 121.0, 247.0, 162.0, 0.5)
with c2:
    sp = st.slider("Superplasticizer (kg/m³)", 0.0, 32.0, 6.0, 0.1)
    coarse = st.slider("Coarse Aggregate (kg/m³)", 801.0, 1145.0, 1050.0, 1.0)
    fine = st.slider("Fine Aggregate (kg/m³)", 594.0, 993.0, 780.0, 1.0)
    age = st.slider("Age (days)", 1, 365, 28)

if st.button("Predict Strength", type="primary"):
    row = pd.DataFrame([[cement, slag, ash, water, sp, coarse, fine, age]], columns=COLS)
    s = float(model.predict(scaler.transform(row))[0])
    if s >= 40:
        grade = "High strength concrete (M40+)"
    elif s >= 20:
        grade = "Normal strength (M20 - M40)"
    else:
        grade = "Low strength"
    st.metric("Predicted compressive strength", f"{s:.2f} MPa")
    st.success(f"{grade}")

with st.expander("How the model was validated"):
    st.write(
        f"Best algorithm: **{metrics['model']}** · R² = **{metrics['r2']:.3f}** · "
        f"MAE = **{metrics['mae']:.2f} MPa** · RMSE = **{metrics['rmse']:.2f} MPa** · "
        f"trained on {metrics['samples']} mixes (80/20 train-test split)."
    )
    col1, col2 = st.columns(2)
    col1.image(os.path.join(BASE, "static", "scatter.png"), caption="Predicted vs Actual")
    col2.image(os.path.join(BASE, "static", "importance.png"), caption="Feature importances")