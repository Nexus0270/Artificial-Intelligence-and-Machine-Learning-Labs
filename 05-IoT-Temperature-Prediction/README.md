# Lab 5: IoT-Based Environmental Temperature Prediction

Predicting ambient temperature from low-cost IoT environmental sensors, comparing five regression models on more than 400,000 telemetry records.

**Task:** supervised regression (plus a supplementary classification) · **Stack:** Python, scikit-learn, pandas, NumPy, Matplotlib, seaborn, Google Colab

---

## What was done

I applied the five-stage data analysis process to IoT telemetry from three devices recorded over seven days. Six sensor readings were used to predict ambient temperature with five regression models, which were compared on R² and MSE. As a supplementary analysis, temperature was grouped into three classes and predicted with a Random Forest classifier.

## Dataset

| Property | Value |
|---|---|
| Source | Environmental sensor telemetry (3 IoT devices, 7 days) |
| Size | 405,184 records × 9 columns |
| Features | `co`, `humidity`, `light` (binary), `lpg`, `motion` (binary), `smoke` |
| Target | `temp` (ambient temperature) |
| Not used as predictors | `ts` (timestamp), `device` (device ID) |

## Methodology

| Stage | Approach |
|---|---|
| **Preprocessing** | Dropped `ts` and `device`, then dropped 958 rows with missing values, leaving **404,226 complete observations**. |
| **Splitting and scaling** | 80/20 split (323,380 train / 80,846 test), seed 42. `StandardScaler` fitted on training data only. |
| **Models** | Linear Regression; Polynomial Regression (degree 2); Decision Tree; Random Forest (50 trees, max depth 15, parallel); SVR (RBF, C = 1.0). |
| **Compute trade-off** | SVR scales poorly with sample count, so it was trained on a 5% sample of the training set and still evaluated on the full test set. |
| **Evaluation** | R² and MSE on the held-out test set; correlation analysis; actual-vs-predicted error analysis. |
| **Supplementary** | Split temperature into three equal-frequency classes (Cool / Normal / Warm) and trained a Random Forest classifier (20 trees, depth 10). |

## Results

| Model | R² | MSE |
|---|---|---|
| Linear Regression | 0.783 | 1.590 |
| Polynomial Regression (deg 2) | 0.807 | 1.414 |
| SVR (RBF, 5% training subset) | 0.836 | 1.202 |
| Decision Tree | 0.926 | 0.539 |
| **Random Forest** | **0.936** | **0.466** |

**Key findings**

- **Tree-based models clearly win.** Random Forest explains 93.6% of the variance and has less than a third of the linear model's MSE. The sensor–temperature relationship is strongly non-linear.
- **Light (r = 0.75) and humidity (r = −0.41)** have the strongest linear relationships with temperature. CO, LPG, smoke and motion are weak (r ≤ 0.14).
- **The gas sensors are redundant.** CO, LPG and smoke correlate at about 1.00 with each other, so they effectively measure the same thing.
- **Error analysis:** most Random Forest predictions sit on the diagonal. The largest errors are at the less common low temperatures, where the model has seen fewer examples.
- **Supplementary classifier:** about **88% accuracy** on the 80,846 test samples (71,417 correct, computed from the confusion matrix). Almost all errors are between neighbouring classes, and Cool ↔ Warm confusions are rare (173 cases).

<p align="center">
  <img src="images/rf_actual_vs_predicted.png" width="460" alt="Random Forest actual vs predicted">
  <img src="images/correlation_heatmap.png" width="400" alt="Correlation heatmap"><br>
  <em>Left: Random Forest actual vs predicted temperature. Right: correlation between sensors and temperature.</em>
</p>

<p align="center">
  <img src="images/model_comparison.png" width="640" alt="Model comparison"><br>
  <em>R² and scaled MSE (MSE/2, so both fit on one axis) for the five models.</em>
</p>

<details>
<summary>More figures</summary>

<p align="center"><img src="images/temperature_distribution.png" width="460" alt="Temperature distribution"></p>
<p align="center"><img src="images/confusion_matrix_temp_classes.png" width="460" alt="Confusion matrix for temperature classes"></p>
</details>

## What I learned

- **Working at scale.** Handling 400k+ rows meant being deliberate about compute. Training SVR on a 5% sample was a pragmatic trade-off, and I documented it as a limitation.
- **Matching the model to the data.** Linear models plateaued near R² = 0.8, while tree ensembles captured the non-linear sensor interactions.
- **Spotting multicollinearity.** The near-perfect CO/LPG/smoke correlation showed redundant sensors, which matters for feature selection and for interpreting the model.
- **Correlation is not predictive contribution.** The heatmap describes linear association only. Model-based importance would be the next step.
- **Leakage-free preprocessing** (scaler fitted on training data only) and reproducible splits.
- **Framing the same data two ways** (regression and classification) to see the problem from a second angle.

## Limitations and next steps

- One random train/test split, SVR trained on 5% of the data, and timestamps and devices not used.
- Next steps: validate across time periods and devices (for example, time-based or device-held-out splits), analyse errors further, and add model-based feature importance.

## How to run

```bash
pip install -r requirements.txt
# put IoT_Telemetry_Sensor_Data.xlsx in data/ (see data/README.md)
jupyter notebook iot_temperature_prediction.ipynb
```
