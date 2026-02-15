# SECOM Yield Failure Detection

### Feature Selection + Nested Cross-Validation + Statistical Validation (Python + JMP)

---
 
## Overview

  

This repository implements an end-to-end semiconductor yield analysis pipeline using the UCI SECOM dataset (591 process signals, 1567 production entities, ~6% failure rate).

  

The objective is to:

  

- Identify key process variables contributing to yield failure

- Build a robust classification model under severe class imbalance

- Validate statistical significance and interpretability using JMP

  

This project demonstrates a hybrid industrial workflow combining machine learning rigor with classical statistical validation.

  

---

  

## Dataset

  

**SECOM – Semiconductor Manufacturing Dataset**

- 1567 samples

- 591 numeric process signals

- Binary label: `-1 = Pass`, `1 = Fail`

- Heavy missingness across signals

- Severe class imbalance (~6% failures)

  

  

---

  

## Repository Structure

  



- `notebooks/`
  - `inspect.ipynb` — dataset exploration and missingness diagnostics
  - `clean.ipynb` — preprocessing, feature engineering, and cleaned dataset export

- `scripts/`
  - `feature_selection_xgb.py` — feature ranking, nested cross-validation, final model training, and export pipeline

- `raw/`
  - `uci-secom.csv` — original SECOM dataset

- `outputs/`
  - `cleaned_data.csv` — preprocessed dataset used for modeling
  - `secom_top40_for_jmp.csv` — top features exported for JMP validation
  - `nested_cv_results.csv` — cross-validation metrics (BER, ROC-AUC)
  - `summary.json` — final model performance summary
  - `final_model.joblib` — trained model pipeline
  - `final_cv_predictions.csv` — cross-validated predictions
  - `top_features_raw.csv` — aggregated feature ranking
  - `fig_roc.png` — ROC curve
  - `fig_final_feature_importances.png` — feature importance visualization
  - `fig_top10_boxplots.png` — top features vs label
  - `fig_corr_top20.png` — correlation heatmap
  - `fig_missing_top30.png` — missingness visualization
  - `jmp_bivariate_feature59.png` — JMP statistical validation (bivariate)
  - `jmp_nominal_logistic.png` — JMP logistic regression summary
  - `jmp_prediction_profiler.png` — JMP prediction profiler output

- `requirements.txt` — project dependencies
- `README.md` — documentation

  

## Methodology

  

### 1. Data Engineering

  

- Removal of constant features

- Removal of features with >50% missing values

- Missing-indicator feature creation (≥20% missing)

- Median imputation

- Standard scaling

- Severe class imbalance handled using SMOTE inside CV pipeline

  

---

  

### 2. Feature Selection

  

Three independent ranking mechanisms:

  

- ANOVA F-test (SelectKBest)

- L1-regularized Logistic Regression (LASSO)

- XGBoost feature importance (fallback: Random Forest)

  

Aggregated top-40 features selected for modeling and JMP export.

  

---

  

### 3. Model Training

  

Nested cross-validation:

  

- Outer CV: StratifiedKFold (10 folds)

- Inner CV: GridSearchCV (3 folds)

- Pipeline: Imputer → Scaler → Feature Selector → SMOTE → Model

  

Primary model:

- XGBoost (fallback: RandomForest)

  

Evaluation metrics:

- Balanced Error Rate (BER)

- ROC-AUC

  

---

  

### 4. Results

  

Cross-validated performance:

  

- ROC-AUC ≈ 0.73

- BER ≈ 0.445

- Balanced Accuracy ≈ 0.555

  

Interpretation:

- Model demonstrates meaningful discrimination under severe class imbalance.

- Individual features explain small variance independently but collectively provide predictive signal.

  

Full metrics available in:

outputs/summary.json

outputs/nested_cv_results.csv

  

## JMP Validation

  

The file: outputs/secom_top40_for_jmp.csv was imported into JMP for statistical validation.

  

Performed analyses:

  

1. Bivariate Fit (Feature 59 vs Pass/Fail)

2. Nominal Logistic Regression

3. Prediction Profiler

  

Artifacts saved in `outputs/`.

  

Purpose:

- Confirm statistical significance of ML-selected features

- Provide odds ratios and likelihood ratio tests

- Enable engineering interpretability via prediction profiler

  

---

  

## Reproducibility

  

### Environment Setup

  

```bash

python  -m  venv  .venv

source  .venv/bin/activate

pip  install  -r  requirements.txt