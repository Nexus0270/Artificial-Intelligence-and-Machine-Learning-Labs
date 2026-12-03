# Lab 2: Combined Cycle Power Plant Output Prediction with Neural Networks

Predicting a power plant's net electrical output (**PE, MW**) from four operating measurements, and comparing a compact single-hidden-layer ANN with a deeper multi-layer network.

**Task:** supervised regression · **Stack:** Python, TensorFlow/Keras, scikit-learn, pandas, Matplotlib, seaborn, Google Colab

---

## What was done

I built and compared two feed-forward neural networks that predict electrical output from ambient temperature (AT), exhaust vacuum (V), ambient pressure (AP) and relative humidity (RH). Both networks used the same data partitions and training settings. Architectures were chosen with validation data only, and the test set was used once, at the end.

## Dataset

| Property | Value |
|---|---|
| Source | Combined Cycle Power Plant dataset (UCI), course-supplied CSV |
| Raw file | 47,844 rows, including repeated header rows and many exact duplicate records |
| After cleaning | **9,527 unique observations**, no missing values |
| Inputs → target | AT (°C), V (cm Hg), AP (mbar), RH (%) → PE (MW, range 420.26 to 495.76) |

## Methodology

| Stage | Approach |
|---|---|
| **Cleaning** | Converted all fields to numeric, discarded unparsable header rows, removed exact duplicates. The deduplication policy is an explicit, documented setting (`DATA_POLICY`) so repeated rows do not get extra weight. |
| **Splitting** | 70 / 15 / 15 train / validation / test (6,667 / 1,430 / 1,430), seed 42. An assertion-based audit confirms no identical input vector appears in two partitions. |
| **Scaling** | `StandardScaler` fitted on training inputs only. |
| **Architecture** | Dense layers, He-normal initialisation, LeakyReLU (slope 0.01), linear output neuron. Adam (lr 0.001), MSE loss, batch size 32, up to 100 epochs with early stopping (patience 12, best weights restored). |
| **Model selection** | ANN hidden size screened over {8, 16, 32, 64}, and **64** was selected. DNN screened over {32-16, 64-32, 64-32-16, 128-64-32}, and **128-64-32** was selected. Both choices used lowest validation MSE. |
| **Metrics** | R², MSE (MW²), RMSE (MW), MAE (MW) on all three partitions. |

## Results

| Model | Partition | MSE (MW²) | RMSE (MW) | MAE (MW) | R² |
|---|---|---|---|---|---|
| ANN (4-64-1) | Train | 17.3148 | 4.1611 | 3.2506 | 0.9398 |
| | Validation | 18.9872 | 4.3574 | 3.3156 | 0.9366 |
| | **Test** | **19.4060** | **4.4052** | **3.4096** | **0.9340** |
| DNN (4-128-64-32-1) | Train | 19.5046 | 4.4164 | 3.3927 | 0.9321 |
| | Validation | 20.9792 | 4.5803 | 3.3983 | 0.9299 |
| | Test | 21.4683 | 4.6334 | 3.4810 | 0.9270 |

| | Single-layer ANN | Multi-layer DNN |
|---|---|---|
| Trainable parameters | **385** | 11,009 (28.6×) |
| Final-fit time | 37.11 s | 13.00 s |
| Test R² | **0.9340** | 0.9270 |
| Test MSE | **19.41 MW²** | 21.47 MW² (10.6% higher) |

**Key findings**

- **The compact ANN won on every partition and every metric**, using about 1/29 of the parameters. Extra depth and capacity did not improve accuracy on this data.
- Both models generalise well. The train-to-validation R² gap is only 0.0032 (ANN) and 0.0022 (DNN).
- The test RMSE of **4.41 MW** gives the error in physical units, which is easier to judge for plant operations than R² alone.
- AT (r = −0.948) and V (r = −0.870) are strongly and negatively correlated with output, and strongly correlated with each other (r = 0.844), so they carry overlapping information. This helps explain why a small network is enough.
- The DNN's shorter final-fit time depends on the environment and is not a general speed advantage.

<p align="center">
  <img src="images/ann_actual_vs_predicted.png" width="720" alt="ANN actual vs predicted"><br>
  <em>Single-layer ANN: actual vs predicted PE on the training, validation and test sets.</em>
</p>

<p align="center">
  <img src="images/r2_and_mse_comparison.png" width="720" alt="R2 and MSE comparison"><br>
  <em>R² and MSE for both networks across all three partitions.</em>
</p>

<details>
<summary>More figures</summary>

<p align="center"><img src="images/correlation_heatmap.png" width="420" alt="Correlation heatmap"></p>
<p align="center"><img src="images/data_distributions.png" width="720" alt="Distributions and box plots"></p>
<p align="center"><img src="images/ann_loss_curve.png" width="420" alt="ANN loss curve"> <img src="images/dnn_loss_curve.png" width="420" alt="DNN loss curve"></p>
</details>

## What I learned

- **Complexity has to earn its place.** A 385-parameter network beat an 11,009-parameter one, so model size should be justified by measured gains.
- **Keep the test set for the final check.** All tuning used validation MSE, which keeps the test result an honest estimate.
- **Data-cleaning policy changes the problem.** Deduplication reduced 47,844 rows to 9,527, so the policy has to be explicit and documented.
- **Guard against leakage in code.** Assertions check that no identical input appears in more than one partition, and the scaler only ever sees training data.
- **Read metrics together.** R², RMSE in MW, loss curves and actual-vs-predicted plots each show something the others miss.
- Hands-on TensorFlow/Keras skills: Sequential models, initialisers, LeakyReLU, early stopping and reproducible seeding.

## Limitations and next steps

- One random split of one dataset. Depth and parameter count changed together, so depth alone cannot be named as the cause.
- Next steps: repeat across several seeds or cross-validation folds, try regularisation and learning-rate choices, and test on data from different operating periods.

## How to run

```bash
pip install -r requirements.txt
# put Power_Plant_Data_Set.csv in data/ (see data/README.md)
jupyter notebook power_plant_ann.ipynb
```

The notebook saves its figures and metric CSVs to the working folder.
