# Concrete Compressive Strength Predictor — live demo

A static, zero-install web demo: **the trained Machine Learning model runs entirely inside your browser** (no server, no signup). Predicts concrete compressive strength (MPa) from 8 mix parameters.

Built with Gradient Boosting (scikit-learn) on 1,030 lab-tested mixes from the UCI Machine Learning Repository.

## What's here

| File | Purpose |
|---|---|
| `index.html` | The demo page |
| `predict.js` | The model's inference logic, converted to plain JavaScript |
| `model.json` | The trained model exported to JSON (trees + scaler) — 175 KB |
| `app.js` | UI logic |
| `style.css` | Styling |
| `scatter.png` / `importance.png` | Model validation plots |

## Try it

Open the deployed page (top right "Open app"), adjust the sliders, click **Predict Strength**. Example: `Cement 270 · Slag 73 · Ash 54 · Water 162 · Superplasticizer 6 · Coarse 1050 · Fine 780 · Age 28` → **≈ 51.7 MPa (M40+)**.

## How <code>model.json</code> was made

1. Repo: [civil-concrete-strength-predictor](https://github.com/adityashirsatrao007/civil-concrete-strength-predictor)
2. `python train_model.py` → trains Gradient Boosting (R² 0.91, MAE 3.29 MPa) and saves `model/model.pkl` + `model/scaler.pkl`.
3. `python export_web_model.py` → serialises the trees and scaler to `web/model.json`.

The JavaScript inference reimplements the standard Gradient Boosting prediction path (scale → walk 300 trees → sum leaf values · learning rate) and was verified to match scikit-learn exactly.

**Teaching demo only — not a certified design tool.** Real construction requires physical cube tests per IS 456 / ACI 318.