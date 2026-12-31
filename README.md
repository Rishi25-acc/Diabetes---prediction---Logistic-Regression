# Diabetes Prediction using Logistic Regression

A machine learning project that predicts whether a patient has diabetes from demographic and clinical features, using logistic regression in Python.

**Author:** K. Rishi

## Overview

The project follows a standard ML pipeline: data loading, exploratory data analysis (EDA), data cleaning, feature encoding, feature scaling, model training and evaluation.

## Dataset

- **File:** `diabetes_prediction_dataset.csv`
- **Size:** 100,000 records, 9 columns
- **Source:** Public Kaggle dataset ("Diabetes prediction dataset"). Please credit the original author here.
- **Target:** `diabetes` (0 = no, 1 = yes), which is imbalanced: 91,500 non-diabetic vs 8,500 diabetic.

| Feature | Description |
|---|---|
| gender | Male / Female / Other |
| age | Age of the patient |
| hypertension | 0 = no, 1 = yes |
| heart_disease | 0 = no, 1 = yes |
| smoking_history | Smoking category |
| bmi | Body Mass Index |
| HbA1c_level | Average blood sugar level over ~3 months |
| blood_glucose_level | Current blood glucose level |
| diabetes | Target variable |

## Project Workflow

1. **Data inspection:** `head`, `info`, `describe`, null and duplicate checks.
2. **Cleaning:** removed duplicate rows (100,000 to 96,146).
3. **EDA:** univariate (age, BMI), bivariate (diabetes by gender, HbA1c boxplot) and multivariate (correlation heatmap) analysis.
4. **Outlier treatment:** removed BMI outliers using the IQR method (96,146 to 90,792 rows).
5. **Encoding:** `gender` mapped to integers; `smoking_history` one-hot encoded with `drop_first=True`.
6. **Split:** 80/20 train-test split, stratified to preserve class balance (`random_state=42`).
7. **Scaling:** `StandardScaler` fitted on the training set only.
8. **Model:** `LogisticRegression(max_iter=1000)`.

## Results

**Accuracy: 96.1%** on the test set (18,159 samples).

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| No diabetes (0) | 0.97 | 0.99 | 0.98 |
| Diabetes (1) | 0.88 | 0.60 | 0.71 |

**Confusion matrix**

| | Predicted No | Predicted Yes |
|---|---|---|
| **Actual No** | 16,595 | 121 |
| **Actual Yes** | 583 | 860 |

### Key findings

- HbA1c level and blood glucose level are the most informative predictors, which matches clinical understanding of diabetes risk.
- Accuracy looks high partly because of class imbalance. Recall for the diabetic class is only 0.60, so the model misses a notable share of actual diabetic patients.

## Future Improvements

- Handle class imbalance (e.g. SMOTE or class weights) to improve recall for the diabetic class.
- Try other algorithms such as Random Forest or Gradient Boosting.
- Tune hyperparameters and the decision threshold.

## Repository Structure

```
Diabetes-Prediction-Logistic-Regression/
├── data/
│   └── diabetes_prediction_dataset.csv
├── notebooks/
│   └── rishi_logistic_regression.py
├── reports/
│   └── Diabetes_Logistic_Regression_Conclusion.docx
└── README.md
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/YOUR-USERNAME/Diabetes-Prediction-Logistic-Regression.git
   cd Diabetes-Prediction-Logistic-Regression
   ```
2. Install the requirements:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. In the script, make sure the data path is `data/diabetes_prediction_dataset.csv` (not the Colab path `/content/...`).
4. Run the script:
   ```bash
   python notebooks/rishi_logistic_regression.py
   ```

## Tech Stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
