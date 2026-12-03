# Lab 1: Motor Fault Detection

Classifying motor condition (**Normal / Minor Fault / Critical Fault**) from 11 sensor readings, and testing rigorously whether the data can support a fault-detection model at all.

**Task:** supervised multi-class classification · **Stack:** Python, pandas, scikit-learn, Matplotlib, seaborn, Google Colab

---

## What was done

I applied the full five-stage data analysis process (collection, preprocessing, modelling, visualisation, interpretation) to a 10,000-record motor dataset with vibration, acoustic, temperature and pressure features. Five classifiers were trained and compared against a majority-class baseline. Several independent checks were then run to find out whether any sensor carries real information about the fault state.

## Dataset

| Property | Value |
|---|---|
| Records | 10,000 rows × 12 columns (11 numeric sensor features + `Engine_Condition`) |
| Features | Vibration amplitude, RMS vibration, vibration frequency, surface and exhaust temperature, acoustic dB and frequency, intake and exhaust pressure, frequency-band energy, amplitude mean |
| Classes | Normal 59.6% · Minor 30.4% · Critical 10.0% (imbalanced) |
| Data quality | 1,423 missing cells (1.19%) across 1,336 rows (13.4%); no duplicates; no IQR outliers |

## Methodology

| Stage | Approach and reasoning |
|---|---|
| **Preprocessing** | Stratified 80/20 split (seed 42) made *before* any fitting. Median imputation, because dropping incomplete rows would have discarded 131 of the 1,000 rare Critical samples. Standardisation, because feature means range from 0.26 to 2,559. |
| **Leakage control** | Imputer and scaler are fitted on the training set only, and wrapped in a scikit-learn `Pipeline` so they are refitted inside every cross-validation fold. |
| **Modelling** | Logistic Regression, Decision Tree (max depth 5), Random Forest (100 trees), SVM (RBF) and k-NN (k = 5), compared with a `DummyClassifier` that always predicts Normal. Class imbalance handled with `class_weight="balanced"` rather than resampling. |
| **Evaluation** | Primary metrics: **macro F1** and **Critical-class recall**, because accuracy is misleading when 60% of samples are Normal. 5-fold stratified CV and a 500-resample bootstrap 95% CI. |
| **Interpretation** | Random Forest impurity importance, permutation importance (10 repeats), one-way ANOVA with a Bonferroni-corrected threshold (0.05/11 = 0.0045), a **shuffled-label sanity check**, and row-normalised confusion matrices. |

## Results

| Model | Accuracy | Macro F1 | Critical recall | CV macro F1 |
|---|---|---|---|---|
| Dummy baseline | 0.596 | 0.249 | 0.000 | 0.249 ± 0.000 |
| Logistic Regression | 0.323 | 0.304 | **0.440** | 0.290 ± 0.005 |
| Decision Tree | 0.236 | 0.221 | 0.455 | 0.233 ± 0.060 |
| Random Forest | 0.592 | 0.252 | 0.000 | 0.256 ± 0.004 |
| SVM (RBF) | 0.335 | 0.302 | 0.335 | 0.308 ± 0.014 |
| k-NN (k = 5) | 0.544 | **0.330** | 0.035 | 0.312 ± 0.004 |

**Key findings**

- **No model meaningfully beat the baseline.** The best macro F1 was 0.330 (k-NN, 95% CI 0.310 to 0.350) against 0.249 for the Dummy model. k-NN trained on *shuffled labels* still scored about 0.31, so the small gain is not evidence of learning.
- The class-weighted models found 34 to 46% of Critical faults, but their accuracy fell to 24 to 34%, about the same as random guessing among three classes (33%).
- Random Forest behaved like the baseline: it predicted Critical for none of the 200 Critical test samples.
- Every feature check agreed that no sensor is informative. The largest pairwise feature correlation is 0.025, and all features are within ±0.021 of the target. Random Forest importance is flat at about 1/11 for every feature. Only `Frequency_Band_Energy` reached p < 0.05 in the ANOVA (p = 0.011), and it failed the Bonferroni threshold.
- **Final choice:** Logistic Regression, for its 44% Critical recall, 0.02 s training time and interpretable coefficients. This is the best of a weak set, and none of the models is reliable enough to deploy on these sensors.

<p align="center">
  <img src="images/model_comparison.png" width="620" alt="Model comparison: accuracy, macro F1 and Critical recall"><br>
  <em>Test-set accuracy, macro F1 and Critical recall. The dashed line marks random guessing (0.33).</em>
</p>

<p align="center">
  <img src="images/confusion_matrices_normalized.png" width="620" alt="Row-normalised confusion matrices"><br>
  <em>Row-normalised confusion matrices. Each row looks almost the same whatever the true class, so the models are not telling the conditions apart.</em>
</p>

<p align="center">
  <img src="images/feature_importance.png" width="620" alt="Impurity and permutation feature importance"><br>
  <em>Impurity importance is flat at 1/11 (dashed line), and permutation importance is close to zero.</em>
</p>

<details>
<summary>More figures</summary>

<p align="center"><img src="images/class_distribution.png" width="420" alt="Class distribution"></p>
<p align="center"><img src="images/class_conditional_densities.png" width="520" alt="Class-conditional densities"></p>
<p align="center"><img src="images/correlation_heatmap.png" width="520" alt="Correlation heatmap"></p>
</details>

## What I learned

- **Always compare against a baseline.** The Dummy classifier and the shuffled-label test showed that a 0.33 macro F1, which looks like a result, was really noise.
- **Pick metrics for the real cost of errors.** In predictive maintenance a missed Critical fault is the most expensive mistake, so macro F1 and Critical recall matter more than overall accuracy.
- **Build leakage-free pipelines.** Split first, fit transforms on training data only, and refit them inside each cross-validation fold.
- **Base preprocessing choices on evidence.** The missing-value pattern, the IQR check and the correlation structure each decided a step, and the rejected alternatives are written down.
- **Report negative results honestly.** Showing, with several independent checks, that the data cannot support a model is more useful than claiming a model that does not work.

## Limitations and next steps

- One dataset and one split, with untuned hyperparameters and no raw time-series signals. The uniform feature distributions suggest the data may be synthetic, but that is an inference, not a confirmed fact.
- Next steps: confirm the labels are derived from the features, tune with cross-validated search, test resampling inside the folds and cost-sensitive thresholds, and use real recordings with engineered spectral features.

## How to run

```bash
pip install -r requirements.txt
# put Motor_Fault_Detection_Dataset.xlsx in data/ (see data/README.md)
jupyter notebook motor_fault_detection.ipynb
```

The notebook also runs in Google Colab. If the dataset is not in `data/`, it asks you to upload it.
