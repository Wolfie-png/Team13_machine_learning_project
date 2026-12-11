Fatema's Run Guide:
From the regression/ folder:
py cleaning/eda.py
py preprocessing/preprocessing_Hla1.py
py Baseline/baseline_regression.py
py Tuned/tuned_regression_fatema.py
py Evaluation/pca_regression.py
py Evaluation/final_evaluation_regression.py     # once, after all tuning
py Evaluation/regression_figures.py
py inference/predict_regression.py

Needed packages: pandas, numpy, scikit-learn, matplotlib, seaborn, optuna, xgboost, joblib, openpyxl.

Before the test set (training data only)
EDA, preprocessing choices and the split (X_test and y_test are created here, then set aside).
Baseline experiments with 5-fold cross-validation.
Optuna tuning.
The PCA experiment.
Choosing the deployed model, by lowest cross-validated RMSE.

At the test set
final_evaluation_regression.py scores every tuned model on X_test/y_test once and saves regression_best.joblib. This is the final test-set results the project requires.

After the test set (describing only)
regression_figures.py uses the test predictions of the deployed model for the predicted-vs-actual, residual and error-heatmap plots.
predict_regression.py prints 3 test bookings as a demo.