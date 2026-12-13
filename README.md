# Team13 Machine Learning Project: City Hotel Booking Demand (H2)

CSE382 end-to-end ML project: regression (ADR), classification (IsCanceled) and clustering on the City Hotel (H2) dataset (79,330 bookings).

- GitHub repository: https://github.com/Wolfie-png/Team13_machine_learning_project
- Submitted commit SHA: `FILL_IN_AT_SUBMISSION`

## Team

| Member | GitHub account | Part |
|---|---|---|
| Menna Shafik | MennaShafik | Classification: models, tuning, final evaluation, saved pipeline, predict function |
| Mustafa | Wolfie-png | Classification: preprocessing, feature review, PCA and LDA, EDA |
| TODO | TODO | Regression |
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

## Regression, clustering and application

TODO (other team members).