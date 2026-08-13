---
title: Concrete Compressive Strength Predictor
emoji: 🧱
colorFrom: teal
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: other
---

# Concrete Compressive Strength Predictor

A free, browser-based Machine Learning demo that predicts the **compressive strength of concrete (MPa)** from its mix ingredients, in milliseconds — no installation needed.

Built with **Gradient Boosting** (scikit-learn) and trained on **1,030 real lab-tested concrete mixes** from the UCI Machine Learning Repository (Prof. I-Cheng Yeh, Chung-Hua University).

## How to use it

1. Adjust the 8 sliders to your mix design (cement, slag, fly ash, water, superplasticizer, coarse + fine aggregate, curing age).
2. Click **Predict Strength**.
3. Read the predicted strength in MPa and its grade (Low / Normal M20-M40 / High M40+).

**Try this mix:** `Cement 270 · Slag 73 · Ash 54 · Water 162 · Superplasticizer 6 · Coarse 1050 · Fine 780 · Age 28` → **≈ 51.7 MPa (M40+)**.

The two plots show how the model was validated (predicted vs actual) and which ingredients matter most (age and cement dominate).

## Model card

| | |
|---|---|
| Task | Regression (predict a number: MPa) |
| Algorithm | Gradient Boosting (winner of 3-way comparison) |
| R² | 0.91 |
| MAE | 3.29 MPa |
| RMSE | 4.75 MPa |
| Samples | 1,030 (80% train / 20% test) |
| Inputs | 8 mix parameters + curing age |
| Target | Compressive strength (MPa) |

## Important caveat

This is a **teaching demo**, not a certified design tool. Real construction still requires physical cube tests and compliance with codes such as IS 456 / ACI 318. The model only knows the data range it was trained on (strength ≈ 2–82 MPa).

## Source & teaching material

The complete project — including a from-zero tutorial README for civil engineering students — lives at:
**https://github.com/adityashirsatrao007/civil-concrete-strength-predictor**

## Dataset citation

I-Cheng Yeh (2007). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67