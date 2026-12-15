# Task 4 – Classification with Logistic Regression

## Breast Cancer Classification Using Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas) ![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab)

**Author:** R. Dipika Reddy  
**Internship:** Elevate Labs AI & ML Internship  
**Task:** 04 – Classification with Logistic Regression

## Objective

Build a binary classifier, standardize numerical features, evaluate classification performance, explain the sigmoid function and investigate classification threshold selection without tuning on the test set.

## Dataset

[Breast Cancer Wisconsin (Diagnostic) Dataset](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data). The standard dataset contains 569 samples, 30 numerical predictors, 357 benign and 212 malignant samples. The original CSV is in `dataset/Breast_Cancer.csv`. Benign is encoded as 0 and malignant as 1. The stratified split uses 455 training and 114 testing samples (72 benign and 42 malignant in testing).

## Tools and methodology

Python, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, Joblib and Google Colab.

1. Inspect missing values, duplicates and numerical distributions.
2. Remove identifiers and empty columns, encode diagnosis and remove duplicate records.
3. Explore class distribution, outliers and correlations; retain potential informative outliers.
4. Split data using stratified 80/20 sampling with random state 42.
5. Fit a pipeline containing median imputation, StandardScaler and LogisticRegression (LBFGS, max_iter=5000) on training data only.
6. Evaluate accuracy, precision, recall, F1, specificity, ROC-AUC and average precision.
7. Use five-fold stratified cross-validation and out-of-fold training probabilities to select a threshold maximizing F1, breaking ties by recall and precision.
8. Compare the default and selected thresholds on held-out test data; export the pipeline and metadata.

## Logistic regression and sigmoid

The linear score is `z = b + w1*x1 + ... + wn*xn`. The sigmoid converts it to a probability: `p = 1 / (1 + exp(-z))`. Predict malignant when `p >= threshold`. Standardization uses `z = (x - mean) / standard deviation`, with statistics fitted on training data. Changing the threshold changes labels, not probabilities or ROC-AUC.

![Sigmoid function](screenshots/sigmoid_function.png)

## Test results

| Metric | Default (0.50) | Tuned (0.65) |
|---|---:|---:|
| Accuracy | 96.49% | 96.49% |
| Precision | 97.50% | 100.00% |
| Recall | 92.86% | 90.48% |
| F1-score | 95.12% | 95.00% |
| Specificity | 98.61% | 100.00% |
| ROC-AUC | 0.9960 | 0.9960 |
| Average precision | 0.9943 | 0.9943 |
| True negatives | 71 | 72 |
| False positives | 1 | 0 |
| False negatives | 3 | 4 |
| True positives | 39 | 38 |

Both thresholds correctly classify 110 of 114 samples. The validation-selected threshold of 0.65 eliminates false positives on this test split but misses one additional malignant sample. The default threshold offers higher malignant recall and slightly higher F1 on this split. These observations illustrate the trade-off, not a clinically validated threshold recommendation. The test set was not used to select the tuned threshold.

![Model comparison](screenshots/model_comparison.png)
![Confusion matrix comparison](screenshots/confusion_matrix_comparison.png)
![ROC curve](screenshots/roc_curve.png)
![Precision recall curve](screenshots/precision_recall_curve.png)
![Threshold analysis](screenshots/threshold_analysis.png)

## Cross-validation and generalization

| Metric | Training | Five-fold CV mean | Testing (0.50) |
|---|---:|---:|---:|
| Accuracy | 98.68% | 97.36% | 96.49% |
| Precision | 100.00% | 97.71% | 97.50% |
| Recall | 96.47% | 95.29% | 92.86% |
| F1-score | 98.20% | 96.40% | 95.12% |
| ROC-AUC | 0.9976 | 0.9958 | 0.9960 |

The training-test accuracy gap is 2.19 percentage points. Fold accuracy ranges from 95.60% to 100%. Results suggest good internal generalization, but do not establish external validity.

![Cross validation](screenshots/cross_validation.png)
![Generalization](screenshots/generalization_analysis.png)

## Feature coefficients

| Feature | Standardized coefficient | Odds ratio |
|---|---:|---:|
| texture_worst | 1.4341 | 4.1958 |
| radius_se | 1.2333 | 3.4326 |
| symmetry_worst | 1.0613 | 2.8900 |
| concave points_mean | 0.9528 | 2.5930 |
| concavity_worst | 0.9114 | 2.4878 |

Coefficients describe changes in log-odds per standard deviation, holding other features constant. Correlation and regularization affect coefficients; they are not causal medical risk factors.

![Feature coefficients](screenshots/feature_coefficients.png)

## Exploratory analysis and additional visualizations

| Visualization | Purpose |
|---|---|
| [Class balance](screenshots/class_distribution.png) | Class balance |
| [Missing data](screenshots/missing_values.png) | Missing data |
| [Feature distributions by diagnosis](screenshots/feature_distributions.png) | Feature distributions by diagnosis |
| [Potential outliers](screenshots/outlier_analysis.png) | Potential outliers |
| [Feature correlations](screenshots/correlation_heatmap.png) | Feature correlations |
| [Target correlations](screenshots/target_correlation.png) | Target correlations |
| [Before and after standardization](screenshots/feature_scaling.png) | Before and after standardization |
| [Default threshold errors](screenshots/confusion_matrix.png) | Default threshold errors |
| [Tuned threshold errors](screenshots/tuned_confusion_matrix.png) | Tuned threshold errors |
| [Predicted probabilities by actual class](screenshots/probability_distribution.png) | Predicted probabilities by actual class |

### Class balance

![Class balance](screenshots/class_distribution.png)

### Missing data

![Missing data](screenshots/missing_values.png)

### Feature distributions by diagnosis

![Feature distributions by diagnosis](screenshots/feature_distributions.png)

### Potential outliers

![Potential outliers](screenshots/outlier_analysis.png)

### Feature correlations

![Feature correlations](screenshots/correlation_heatmap.png)

### Target correlations

![Target correlations](screenshots/target_correlation.png)

### Before and after standardization

![Before and after standardization](screenshots/feature_scaling.png)

### Default threshold errors

![Default threshold errors](screenshots/confusion_matrix.png)

### Tuned threshold errors

![Tuned threshold errors](screenshots/tuned_confusion_matrix.png)

### Predicted probabilities by actual class

![Predicted probabilities by actual class](screenshots/probability_distribution.png)

## Project structure

```text
Task-4 Classification with Logistic Regression/
├── Logistic_Regression.ipynb
├── README.md
├── requirements.txt
├── .gitignore
├── dataset/
│   └── Breast_Cancer.csv
├── models/
│   ├── logistic_regression_pipeline.joblib
│   └── model_metadata.joblib
├── results/       # 9 CSV files
└── screenshots/   # 19 PNG visualizations
```

## Exported results

- [classification_report.csv](results/classification_report.csv)
- [cleaned_breast_cancer.csv](results/cleaned_breast_cancer.csv)
- [cross_validation_results.csv](results/cross_validation_results.csv)
- [feature_coefficients.csv](results/feature_coefficients.csv)
- [generalization_analysis.csv](results/generalization_analysis.csv)
- [misclassified_samples.csv](results/misclassified_samples.csv)
- [model_performance.csv](results/model_performance.csv)
- [predictions.csv](results/predictions.csv)
- [threshold_analysis.csv](results/threshold_analysis.csv)

## How to run

1. Clone or download this repository.
2. Open `Logistic_Regression.ipynb` in [Google Colab](https://colab.research.google.com/).
3. Run the cells in order and upload `dataset/Breast_Cancer.csv` when prompted.
4. Download the generated ZIP containing results, screenshots and models.

The notebook uses Colab-specific upload/download helpers. For local Jupyter execution, install dependencies with `pip install -r requirements.txt`, replace the Colab upload cell with a local dataset path and omit the Colab download call. Colab is recommended because local Windows application control previously blocked Scikit-learn imports.

## Saved model usage

The pipeline includes imputation and standardization. The separate metadata stores feature names, class mapping, selected threshold and Scikit-learn version. Use compatible package versions and load only trusted Joblib files. The pipeline's `predict()` uses the default decision rule; apply the stored threshold explicitly for tuned predictions.

```python
import joblib
import pandas as pd

model = joblib.load("models/logistic_regression_pipeline.joblib")
metadata = joblib.load("models/model_metadata.joblib")
data = pd.read_csv("results/cleaned_breast_cancer.csv")
X = data[metadata["feature_names"]].head(5)
probabilities = model.predict_proba(X)[:, 1]
predictions = (probabilities >= metadata["selected_threshold"]).astype(int)
print(predictions)
```

This is a usage demonstration, not an independent evaluation.

## Learning outcomes and conclusion

- Binary classification and leakage-aware preprocessing.
- Interpretation of confusion matrices, precision, recall, F1 and ROC-AUC.
- Sigmoid probabilities and validation-based threshold selection.
- Stratified cross-validation, standardized coefficients and reusable pipelines.

Logistic Regression achieved 96.49% held-out accuracy and 0.9960 ROC-AUC. Threshold tuning illustrated the precision-recall trade-off rather than improving every metric. Future work could explore probability calibration, regularization and external validation.

**Limitations:** Small dataset, correlated predictors, linear log-odds assumption and lack of external or clinical validation. This project is for educational purposes only and is not intended for clinical diagnosis.
