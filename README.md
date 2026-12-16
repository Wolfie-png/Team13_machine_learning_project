# Team13 Machine Learning Project: City Hotel Booking Demand (H2)

CSE382 end-to-end ML project: regression (ADR), classification (IsCanceled) and clustering on the City Hotel (H2) dataset (79,330 bookings).

- GitHub repository: https://github.com/Wolfie-png/Team13_machine_learning_project
- Submitted commit SHA: `FILL_IN_AT_SUBMISSION`

## Team

| Member | GitHub account | Part |
|---|---|---|
| Menna Shafik | MennaShafik | Classification: models, tuning, final evaluation, saved pipeline, predict function |
| Mustafa | Wolfie-png | Classification: preprocessing, feature review, PCA and LDA, EDA |
| Hla Sakr | hla-sakr | Regression: preprocessing, KNN and XGBoost models, baseline and hyperparameter tuning |
| Fatema Alzahraa Mohamed | fatemaalzahraa2006 | Regression: data cleaning and preprocessing, EDA, feature review, Ridge Regression, Decision Tree and Random Forest models, hyperparameter tuning, and PCA analysis |
| TODO | TODO | Clustering and application |

## Environment setup

Tested with Python 3.10.

```
pip install -r requirements.txt
```

The dataset `H2.csv` must be in the `data/` folder.

## Classification: run commands

All commands run from the project root.

| Step | Command |
|---|---|
| Untuned baselines (Logistic Regression, Random Forest, XGBoost) | `python src/classification/models.py base` |
| Logistic Regression tuning (grid, 10 combinations) | `python src/classification/models.py lr` |
| XGBoost tuning (Optuna, 25 trials) | `python src/classification/models.py xgb` |
| Random Forest tuning (Optuna, 20 trials, takes several hours) | `python src/classification/models.py rf` |
| Train vs validation gap check | `python src/classification/models.py gap` |
| Original vs PCA vs LDA comparison | `python src/classification/models.py pca` |
| Final model: single test-set evaluation, saves the pipeline | `python src/classification/final_model.py` |
| Predict one booking (loads the saved pipeline) | `python src/inference/classification_predict.py` |
| Check that the predict function matches the pipeline | `python tests/check_classification_predict.py` |

Also in `src/classification/`: `eda_plots.py`, `feature_review.py`, `pca_analysis.py`, `lda_analysis.py` (EDA, feature review, PCA explained variance and LDA plots). Their outputs are in `outputs/`.

## Experimental protocol

- Prediction point: booking creation. Leakage columns are excluded (see `src/classification/features.py`, which records the reason for every dropped column).
- Split: grouped 80/20 split (identical feature rows stay together), seed 42. The test set is used once, by `final_model.py`.
- Model selection: 5-fold StratifiedGroupKFold on the training set. Rule: highest CV F1, ties broken by ROC-AUC, then training cost.
- Hyperparameter search spaces and optimized metric (F1) are printed by `models.py` and saved in `outputs/classification_tuning_log.txt`.

## Final classification model

Tuned XGBoost. Test-set results (15,671 bookings, evaluated once): accuracy 0.8130, precision 0.8058, recall 0.7163, F1 0.7584, ROC-AUC 0.9064, PR-AUC 0.8852. Details: `outputs/classification_test_results.txt`.

## Saved artifacts

The trained pipeline is saved to `artifacts/classification_final_pipeline.joblib`. It is not stored in Git or in the submission ZIP. Regenerate it with `python src/classification/final_model.py`. The predict function loads this file and never retrains.

## Regression: ADR Prediction

The regression task predicts the **Average Daily Rate (ADR)** of a hotel booking using booking-related features from the City Hotel (H2) dataset.

### Regression: Run Commands

All commands run from the project root, inside `src/regression/` unless otherwise stated.

| Step                      | Command                                            | Description                                                                                                                                    |
| ------------------------- | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Data cleaning             | `python cleaning/cleaning1.py`                     | Cleans the original dataset and saves `dataset_cleaned1.csv`.                                                                                  |
| Exploratory Data Analysis | `python cleaning/eda.py`                           | Analyzes ADR distribution, missing values, correlations, duplicates, and other data patterns.                                                  |
| Preprocessing             | `python preprocessing/preprocessing_Hla1.py`       | Prepares features, removes leakage columns and the extreme ADR record, creates grouped train/test splits, and defines preprocessing pipelines. |
| Baseline models           | `python Baseline/baseline_regression_hla.py`       | Evaluates baseline KNN and XGBoost models using five-fold GroupKFold cross-validation.                                                         |
| Other baseline models     | `python Baseline/baseline_regression_fatema.py`    | Evaluates Linear Regression, Decision Tree, and Random Forest using five-fold GroupKFold cross-validation.                                                               |
| Hyperparameter tuning     | `python Tuned/tuned_regression_hla.py`             | Tunes KNN and XGBoost using Optuna (30 and 40 trials, respectively).                                                                           |
| Other tuned models        | `python Tuned/tuned_regression_fatema.py`          | Uses Optuna to tune Ridge Regression, Decision Tree, and Random Forest. Performs five-fold GroupKFold cross-validation                         |
| PCA experiment            | `python Evaluation/pca_regression.py`              | Compares original features with PCA-transformed features for Linear Regression and Decision Tree.                                              |
| Final evaluation          | `python Evaluation/final_evaluation_regression.py` | Evaluates all tuned regression models on the held-out test set and saves the selected model.                                                   |
| Visualizations            | `python Evaluation/regression_figures.py`          | Generates regression comparison and evaluation plots.                                                                                          |
| ADR prediction            | `python Inference/predict_regression.py`           | Loads the saved best pipeline and demonstrates ADR predictions.                                                                                |

### Required Packages

The regression pipeline uses the following dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn optuna xgboost joblib openpyxl
```

### Experimental Protocol

The regression pipeline follows a training-only development and model-selection process to prevent data leakage.

- **Prediction point:** Initial booking creation. Features that contain information unavailable at booking time are excluded.
- **Target:** `ADR` (Average Daily Rate).
- **Cleaning:** The original dataset contains 79,330 bookings. Exact duplicate records are retained because the dataset does not provide a unique booking identifier to prove that they are erroneous. The `Company` column is dropped because approximately 95% of its values are missing.
- **Extreme ADR handling:** One record with ADR = 5,400 is excluded from regression only. It caused unusually large prediction errors during cross-validation, particularly for Random Forest. Zero-ADR bookings and ordinary IQR outliers are retained.
- **Feature selection:** The following columns are excluded: `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, `BookingChanges`, and `DaysInWaitingList`.
- **Feature engineering:** `TotalNights` is created by adding weekend and weekday nights. `Agent` is treated as a categorical identifier rather than a numerical measurement.
- **Missing values:** Numerical features use median imputation, `Children` uses most-frequent imputation, and categorical features use the `"Missing"` category.
- **Encoding:** Categorical features are transformed using One-Hot Encoding. Categories with fewer than 20 observations are grouped together.
- **Scaling:** Numerical features are scaled for KNN. Scaling is disabled for XGBoost because tree-based models do not generally require it.
- **Data splitting:** An approximately 80/20 grouped split is used with `random_state=42`. Identical feature rows are assigned to the same group to prevent them from crossing training and testing partitions.
- **Cross-validation:** Five-fold GroupKFold is used for model evaluation and hyperparameter tuning. Preprocessing is included inside each model pipeline and fitted separately within each training fold.

The final split contains:

| Dataset      | Number of bookings |
| ------------ | -----------------: |
| Training set |             63,397 |
| Test set     |             15,932 |
| Total        |             79,329 |

### Regression Models

Five regression models are compared:

| Model            | Algorithm                           |
| ---------------- | ----------------------------------- |
| KNN              | K-Nearest Neighbors Regressor       |
| XGBoost          | Extreme Gradient Boosting Regressor |
| Ridge Regression | Regularized Linear Regression       |
| Decision Tree    | Decision Tree Regressor             |
| Random Forest    | Random Forest Regressor             |

#### Baseline Experiments

The baseline models are evaluated using five-fold GroupKFold cross-validation.

KNN and XGBoost are implemented with different preprocessing configurations:

- KNN uses numerical scaling because it relies on distance calculations.
- XGBoost uses unscaled numerical features because its decision-tree structure does not require feature scaling.

The baseline results establish a reference for measuring the improvement achieved through hyperparameter tuning.

#### Hyperparameter Tuning

Optuna is used to optimize the regression models using five-fold GroupKFold cross-validation.

The number of trials for each model is:

**Hla's Models:**
- **KNN:** 30 trials.
- **XGBoost:** 40 trials.
  
**Fatema's Models:**
- **Ridge Regression:** 15 trials.
- **Decision Tree:** 30 trials.
- **Random Forest:** 20 trials, with a maximum search time of two hours.
The optimization objective is to minimize the average validation RMSE.

For KNN and XGBoost, the TPE sampler suggests promising hyperparameter combinations based on previous trials. The objective is to minimize the mean cross-validated RMSE.

All tuning is performed using the training set. The test set remains untouched.

### PCA Experiment

The PCA experiment investigates whether dimensionality reduction improves regression performance.

The experiment compares:

- Original preprocessed features.
- PCA retaining 90% of explained variance.
- PCA retaining 95% of explained variance.
- PCA retaining 99% of explained variance.

PCA is evaluated for Linear Regression and Decision Tree using pipelines, ensuring that PCA is fitted on training folds only.

After preprocessing, the dataset contains 226 features. The number of principal components required is:

| Explained Variance | Number of Components |
| ------------------ | -------------------: |
| 80%                |                   14 |
| 90%                |                   23 |
| 95%                |                   35 |
| 99%                |                   79 |

**Conclusion:** The original features outperform PCA-transformed features for both evaluated models. PCA reduces dimensionality but also reduces predictive performance in this experiment.

PCA is conducted as a separate dimensionality-reduction experiment; the main tuned models are trained using the original preprocessed features.

### Final Regression Model

The final model is selected using the **lowest mean cross-validated RMSE** among all tuned regression models.

The final test-set evaluation is performed once, after all models have been tuned.

The selected model is **XGBoost**.

#### Final Test-Set Results

| Model            | Test MAE | Test RMSE | Test R² |
| ---------------- | -------: | --------: | ------: |
| XGBoost          |   8.3981 |   14.8623 |  0.8605 |
| Random Forest    |   8.5196 |   15.9378 |  0.8395 |
| Decision Tree    |  10.5624 |   19.6054 |  0.7572 |
| KNN              |  12.5985 |   20.5444 |  0.7334 |
| Ridge Regression |  15.7974 |   23.2346 |  0.6590 |

XGBoost achieved the lowest test RMSE and the highest test R². It explains approximately 86.05% of the variation in ADR on the held-out test set.

### Regression Visualizations

Run:

```bash
python Evaluation/regression_figures.py
```

The script generates:

1. Baseline vs. tuned cross-validation RMSE.
2. Evaluation metrics heatmap.
3. Cross-validation vs. test RMSE comparison.
4. Predicted vs. actual ADR plot.
5. Residual analysis plots.
6. Prediction-error heatmap by arrival month and room type.
7. Feature importance plot.

All generated figures are saved in:

```text
results/figures/
```

### Regression Inference

Run:

```bash
python Inference/predict_regression.py
```

The inference script:

- Loads `artifacts/regression_best.joblib`.
- Accepts booking information as input.
- Applies the saved preprocessing pipeline.
- Predicts the booking's ADR without retraining the model.
- Provides a demonstration using a new booking and three real booking examples.

The `predict_adr()` function provides the prediction interface, while `get_category_options()` returns the available categorical values for application dropdowns.

### Regression Artifacts and Outputs

Important generated files include:

| File                                        | Description                                    |
| ------------------------------------------- | ---------------------------------------------- |
| `artifacts/regression_knn_tuned.joblib`     | Tuned KNN pipeline.                            |
| `artifacts/regression_xgboost_tuned.joblib` | Tuned XGBoost pipeline.                        |
| `artifacts/regression_best.joblib`          | Selected final regression pipeline.            |
| `results/final_test_results_regression.csv` | Final test-set comparison of all tuned models. |
| `results/selected_regression_model.json`    | Selected model information.                    |
| `results/tuned_regression_hla_results.csv`  | KNN and XGBoost tuning results.                |
| `results/optuna_trials_knn.csv`             | KNN Optuna trial history.                      |
| `results/optuna_trials_xgboost.csv`         | XGBoost Optuna trial history.                  |
| `results/pca_regression_results.csv`        | PCA experiment results.                        |
| `results/figures/`                          | Generated regression figures.                  |

**Important:** The final evaluation script should only be executed after all tuned model artifacts have been generated. The test set must not be reused for further tuning or model selection.


## clustering and 

TODO (other team members).

## Application (Streamlit)

One app with five pages. It only loads saved models and result files. It never trains anything.

## Team

| Member | GitHub account | Part |
|---|---|---|
| Menna Shafik | MennaShafik | Home.py and 1_Classification.py |
| Hla Sakr | hla-sakr | 3_Clustering.py and 4_Summary.py |
| Fatema Alzahraa Mohamed | fatemaalzahraa2006 | 2_Regression.py |

### Install and run

Run both commands from the project root.

```
pip install -r requirements.txt
py -m streamlit run app/Home.py
```

The app opens at http://localhost:8501.

### Libraries

| Library | Used for |
|---|---|
| streamlit | The app and the page navigation |
| pandas, numpy | Reading CSV files and building the input row |
| plotly | Charts on the Home page |
| joblib | Loading the saved `.joblib` models |
| scikit-learn, xgboost | Needed to load the saved models (use the versions in `requirements.txt`) |

### Pages, files and libraries

**Home** (`app/Home.py`)
- Files: `data/originaldataset.csv`
- Libraries: streamlit, pandas, plotly
- Shows: dataset statistics and charts.

**Classification** (`app/pages/1_Classification.py`)
- Files: `artifacts/classification_final_pipeline.joblib`, `outputs/classification_app_options.json`
- Libraries: streamlit, pandas, joblib, scikit-learn, xgboost
- Shows: predicts whether a booking will be cancelled.

**Regression** (`app/pages/2_Regression.py`)
- Files: `artifacts/regression_best.joblib` (or `src/regression/artifacts/regression_best.joblib`), `src/regression/preprocessing/preprocessing_Hla1.py`, `src/regression/X_train.csv`, the CSV files and figures in `src/regression/results/`
- Libraries: streamlit, pandas, joblib, scikit-learn, xgboost
- Shows: predicts ADR, plus the model comparison and tuning results.

**Clustering** (`app/pages/3_Clustering.py`)
- Files: `artifacts/kmeans.joblib`, `artifacts/preprocessor.joblib`, `artifacts/feature_config.joblib`, and the clustering CSV tables and PNG figures in `outputs/` (for example `kmeans_full_clusters.csv`, `kmeans_tuning.csv`, `fair_comparison.csv`, `*_pca.png`)
- Libraries: streamlit, pandas, joblib, scikit-learn
- Shows: the clustering results, the segment profiles, and which segment a new booking belongs to.

**Summary** (`app/pages/4_Summary.py`)
- Files: the classification results in `outputs/`, the regression results in `src/regression/results/`, the clustering results in `outputs/`, and `artifacts/kmeans.joblib`
- Libraries: streamlit, pandas, joblib, scikit-learn
- Shows: the final results of all three tasks in one page.

### Model files (not stored in Git)

The classification and regression models are not in the repository. Create them on each laptop, including the demo laptop:

```
python src/classification/final_model.py --force
cd src/regression
python Tuned/tuned_regression_hla.py
python Evaluation/final_evaluation_regression.py
cd ../..
```

`--force` is needed only if `outputs/classification_test_results.txt` already exists. These scripts can overwrite files in `outputs/` and `src/regression/results/`, so afterwards restore the team's results with `git checkout -- outputs` and `git checkout -- src/regression/results`.

The clustering files are already in `artifacts/`. They must be saved with the same scikit-learn version as in `requirements.txt`. If they were not, regenerate them by running the clustering notebook in `src/clustering/`.

### Common problems

- `File does not exist: app\Home.py`: run the command from the project root.
- A red error about a missing model file: create the model as shown above.
- A yellow `Missing file` message: the file named in the message is missing from the folder.
