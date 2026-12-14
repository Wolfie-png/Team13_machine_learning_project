## Fatema's Regression Pipeline — Run Guide

Run the following commands from the `regression/` directory, in the specified order:

```bash
py cleaning/eda.py
py preprocessing/preprocessing_Hla1.py
py Baseline/baseline_regression.py
py Tuned/tuned_regression_fatema.py
py Evaluation/pca_regression.py
py Evaluation/final_evaluation_regression.py
py Evaluation/regression_figures.py
py inference/predict_regression.py
```

### Required Packages

Install the following dependencies before running the pipeline:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn optuna xgboost joblib openpyxl
```

### Execution Workflow

The pipeline is divided into three stages to ensure that the test set remains unseen during model development and selection.

#### 1. Before Test-Set Evaluation

All model development and selection decisions are made using the training data only.

- **EDA:** Explore the dataset and identify relevant patterns.
- **Preprocessing:** Apply the selected preprocessing steps and create the training and test splits (`X_test` and `y_test`). Set the test set aside without using it for model development.
- **Baseline Experiments:** Train baseline regression models using 5-fold cross-validation.
- **Hyperparameter Tuning:** Optimize model hyperparameters using Optuna.
- **PCA Experiment:** Evaluate the effect of dimensionality reduction on regression performance.
- **Model Selection:** Select the model to deploy based on the lowest cross-validated RMSE.

#### 2. Final Test-Set Evaluation

Run:

```bash
py Evaluation/final_evaluation_regression.py
```

This script evaluates all tuned models on `X_test` and `y_test` exactly once.

It also:
- Compares the models using their test-set performance.
- Identifies the deployed model.
- Saves the selected model as `regression_best.joblib`.

**These results constitute the project's final test-set evaluation.** The test set must not be reused for further model tuning or selection.

#### 3. Post-Evaluation: Visualization and Inference Demo

After final test-set evaluation, run the following scripts:

**Regression visualizations**
```bash
py Evaluation/regression_figures.py
```
Generates:
- Predicted vs. Actual plot.
- Residual plot.
- Error heatmap.

These visualizations use the deployed model's test predictions to illustrate its performance.

**Inference demonstration**
```bash
py inference/predict_regression.py
```
Loads the saved `regression_best.joblib` model and prints predictions for three test bookings as a demonstration.

*Note: The visualization and inference scripts are for reporting and demonstration only. They do not involve further model training or tuning.*

## Hla's Regression Pipeline — Run Guide

Run the following commands from the `src/regression/` directory, in the specified order:

```bash
py cleaning/eda.py
py preprocessing/preprocessing_Hla1.py
py Baseline/baseline_regression_hla.py
py Tuned/tuned_regression_hla.py
```

### Required Packages

```bash
pip install pandas numpy scikit-learn matplotlib optuna xgboost joblib openpyxl
```

### Execution Workflow

#### 1. Before Final Test-Set Evaluation

- **Data Cleaning:** Clean the original hotel booking dataset and save the cleaned dataset.
- **Preprocessing:** Prepare the features, handle missing values, encode categorical variables, and apply scaling when required. Create the grouped training and test splits.
- **Baseline Experiments:** Train and evaluate the baseline KNN and XGBoost regression models using five-fold GroupKFold cross-validation.
- **Hyperparameter Tuning:** Use Optuna with the TPE sampler to optimize both models:
  - KNN: 30 trials.
  - XGBoost: 40 trials.
- **Model Evaluation:** Evaluate the best configurations using five-fold cross-validation and save the tuned models and results.

#### 2. Final Test-Set Evaluation

Run:

```bash
py Evaluation/final_evaluation_regression.py
```

This script evaluates the tuned KNN and XGBoost models alongside the other team's tuned regression models using the held-out test set.

The selected model is saved as `artifacts/regression_best.joblib`.

#### 3. Post-Evaluation: Visualization and Inference

**Regression Visualizations**

```bash
py Evaluation/regression_figures.py
```

Generates comparison plots and regression evaluation figures, including predicted vs. actual values, residuals, and feature importance.

**Inference Demonstration**

```bash
py Inference/predict_regression.py
```

Loads the selected regression model and demonstrates ADR predictions for booking examples.
