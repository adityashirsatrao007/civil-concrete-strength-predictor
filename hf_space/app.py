import os
import json
import joblib
import pandas as pd
import gradio as gr

BASE = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE, "model.pkl"))
scaler = joblib.load(os.path.join(BASE, "scaler.pkl"))
COLS = joblib.load(os.path.join(BASE, "feature_columns.pkl"))
metrics = json.load(open(os.path.join(BASE, "metrics.json")))


def predict(cement, slag, ash, water, sp, coarse, fine, age):
    row = pd.DataFrame(
        [[cement, slag, ash, water, sp, coarse, fine, age]], columns=COLS
    )
    strength = float(model.predict(scaler.transform(row))[0])
    if strength >= 40:
        grade = "High strength concrete (M40+)"
    elif strength >= 20:
        grade = "Normal strength (M20 - M40)"
    else:
        grade = "Low strength"
    return f"**{strength:.2f} MPa** — {grade}", strength


with gr.Blocks(title="Concrete Strength Predictor") as demo:
    gr.Markdown(
        "# Concrete Compressive Strength Predictor\n"
        f"*ML demo for civil engineering · Gradient Boosting · "
        f"R² = {metrics['r2']:.3f} · MAE = {metrics['mae']:.2f} MPa · "
        f"{metrics['samples']} lab-tested samples.*"
    )
    with gr.Row():
        with gr.Column():
            cement = gr.Slider(102, 540, 270, step=0.5, label="Cement (kg/m³)")
            slag = gr.Slider(0, 360, 73, step=0.5, label="Blast Furnace Slag (kg/m³)")
            ash = gr.Slider(0, 200, 54, step=0.5, label="Fly Ash (kg/m³)")
            water = gr.Slider(121, 247, 162, step=0.5, label="Water (kg/m³)")
        with gr.Column():
            sp = gr.Slider(0, 32, 6, step=0.1, label="Superplasticizer (kg/m³)")
            coarse = gr.Slider(801, 1145, 1050, step=1, label="Coarse Aggregate (kg/m³)")
            fine = gr.Slider(594, 993, 780, step=1, label="Fine Aggregate (kg/m³)")
            age = gr.Slider(1, 365, 28, step=1, label="Age (days)")
    btn = gr.Button("Predict Strength", variant="primary")
    out = gr.Markdown()
    num = gr.Number(label="Strength (MPa)", visible=False)
    btn.click(predict, [cement, slag, ash, water, sp, coarse, fine, age], [out, num])
    gr.Markdown(
        f"Trained on {metrics['samples']} lab-tested mixes (UCI dataset, Prof. I-Cheng Yeh). "
        "Demo only — not a certified design tool. See the full project: "
        "github.com/adityashirsatrao007/civil-concrete-strength-predictor"
    )
    with gr.Row():
        gr.Image("scatter.png", label="Predicted vs Actual (test set)")
        gr.Image("importance.png", label="Feature importances")


if __name__ == "__main__":
    demo.launch()
