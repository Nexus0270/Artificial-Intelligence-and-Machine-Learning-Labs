# Artificial Intelligence and Machine Learning Labs

Five hands-on AI and machine learning projects from **EFB4063 Artificial Intelligence and Applications** at **Universiti Teknologi PETRONAS** (2026). Each project covers the full data-analysis workflow (collection, preprocessing, modelling, visualisation and interpretation) on an engineering or business dataset, and ends with a written analysis of the results and their limitations.

![Python](https://img.shields.io/badge/Python-3-blue) ![scikit--learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00) ![PandasAI](https://img.shields.io/badge/PandasAI-LLM-purple) ![Google Colab](https://img.shields.io/badge/Google-Colab-f9ab00)

---

## Projects

| # | Project | Problem type | Methods | Headline result |
|---|---|---|---|---|
| 01 | [Motor Fault Detection](01-Motor-Fault-Detection/) | 3-class classification | Logistic Regression, Decision Tree, Random Forest, SVM, k-NN, permutation importance, ANOVA | Showed, with a baseline, a shuffled-label test and three importance analyses, that the sensors carry no fault signal (best macro F1 0.33 vs 0.25 baseline) |
| 02 | [Power Plant Output Prediction](02-Power-Plant-Output-Prediction/) | Regression | Single-layer ANN vs deep NN (TensorFlow/Keras) | A 385-parameter ANN beat an 11,009-parameter DNN: **test R² 0.934, RMSE 4.41 MW** |
| 03 | [Market Basket Analysis](03-Market-Basket-Analysis/) | Unsupervised, association rules | Apriori (mlxtend), support / confidence / lift | 164 positive rules; strongest {Meat, Milk} → {Cheese, Eggs}, **lift 2.09** |
| 04 | [Smart Grid Generative AI](04-Smart-Grid-Generative-AI/) | LLM-assisted EDA | PandasAI v3, LiteLLM, gpt-oss-120b, pandas verification | 10/13 LLM answers correct; verification caught a hidden binning bug and a sign misreading |
| 05 | [IoT Temperature Prediction](05-IoT-Temperature-Prediction/) | Regression | Linear, Polynomial, Decision Tree, Random Forest, SVR | Random Forest **R² 0.936** on an 80,846-sample test set (404k records in total) |

Each project folder has its own README covering **what was done, the methodology, the tools used, the results and what I learned**, plus the notebook and the key figures.

## Skills demonstrated

- **Machine learning:** classification, regression, neural networks, ensemble methods, association rule mining, model selection and tuning on validation data
- **Evaluation:** choosing metrics for imbalanced data (macro F1, per-class recall), R² / MSE / RMSE / MAE, cross-validation, bootstrap confidence intervals, baselines and sanity checks
- **Data engineering:** cleaning, imputation, deduplication policies, leakage-free pipelines, scaling, one-hot transaction encoding, feature engineering
- **Interpretation:** correlation analysis, feature importance (impurity, permutation, ANOVA), error analysis, confusion matrices
- **Generative AI:** connecting an LLM to a data workflow (PandasAI + LiteLLM), prompt design, checking LLM-generated code, rate-limit handling, secrets management
- **Communication:** IEEE-style technical reports with clear conclusions, limitations and next steps

## Tech stack

Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · mlxtend · PandasAI · LiteLLM · Matplotlib · seaborn · Google Colab · Jupyter

## Repository structure

```
Artificial-Intelligence-and-Machine-Learning-Labs/
├── README.md
├── 01-Motor-Fault-Detection/
│   ├── README.md                    # summary, methodology, results, takeaways
│   ├── motor_fault_detection.ipynb  # full code
│   ├── requirements.txt
│   ├── data/README.md               # where to get the dataset
│   └── images/                      # key figures
├── 02-Power-Plant-Output-Prediction/
├── 03-Market-Basket-Analysis/
├── 04-Smart-Grid-Generative-AI/
└── 05-IoT-Temperature-Prediction/
```

## Running the notebooks

```bash
cd 02-Power-Plant-Output-Prediction      # any lab folder
pip install -r requirements.txt
jupyter notebook
```

All notebooks were developed in **Google Colab** and still run there. If a dataset is not in the lab's `data/` folder, the notebook asks you to upload it. Datasets are not committed: each `data/README.md` gives the source or describes the expected file.

## Team

These labs were completed as group coursework (Group 6) with Muhammad Azri bin Ibrahim, Muhammad Hilmi bin Jamalodin and Syarifuddin bin Alan Taslim. The write-ups in this repository are my own summaries of our work.

**Muhammad Hakeem**, Computer Engineering, Universiti Teknologi PETRONAS
