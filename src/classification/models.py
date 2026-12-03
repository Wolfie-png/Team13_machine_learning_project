import sys
import time
from pathlib import Path

import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedGroupKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from classification.preprocessing import (
    build_preprocessor,
    build_pca_preprocessor,
    build_lda_preprocessor,
)

RANDOM_STATE = 42
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]


def get_training_setup():
    df = load_data()
    X_train, X_test, y_train, y_test = split_classification_data(df)
    groups = pd.util.hash_pandas_object(X_train, index=False)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return X_train, y_train, groups, cv


def make_pipeline(model, preprocessor_builder=build_preprocessor):
    return Pipeline([("preprocessor", preprocessor_builder()), ("classifier", model)])


def evaluate_cv(name, model, X_train, y_train, groups, cv, preprocessor_builder=build_preprocessor):
    pipe = make_pipeline(model, preprocessor_builder)

    start = time.time()
    scores = cross_validate(
        pipe, X_train, y_train, groups=groups, cv=cv, scoring=METRICS, n_jobs=1
    )
    elapsed = time.time() - start

    print(f"\n===== {name} (CV on training set) =====")
    for m in METRICS:
        v = scores[f"test_{m}"]
        print(f"{m}: {v.mean():.4f} (std: {v.std():.4f})")
    print(f"Time: {elapsed:.1f} s")

    preds = cross_val_predict(pipe, X_train, y_train, groups=groups, cv=cv, n_jobs=1)
    print("Out-of-fold confusion matrix:")
    print(confusion_matrix(y_train, preds))


def tune_model(name, model, param_dist, X_train, y_train, groups, cv, n_iter=15):
    pipe = make_pipeline(model)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=False,
    )
    start = time.time()
    search.fit(X_train, y_train, groups=groups)
    elapsed = time.time() - start

    print(f"\n===== {name} tuning =====")
    print("Search space:", param_dist)
    print("Optimized metric: F1")
    print(f"Best CV F1: {search.best_score_:.4f}")
    print("Best params:", search.best_params_)
    print(f"Tuning time: {elapsed:.1f} s")

    return {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}


def tune_model_optuna(name, model_fn, param_dist, X_train, y_train, groups, cv, n_trials=25):
    def objective(trial):
        params = {
            k.replace("classifier__", ""): trial.suggest_categorical(k, v)
            for k, v in param_dist.items()
        }
        pipe = make_pipeline(model_fn(**params))
        scores = cross_validate(
            pipe, X_train, y_train, groups=groups, cv=cv, scoring="f1", n_jobs=1
        )
        return scores["test_score"].mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE)
    )
    start = time.time()
    study.optimize(objective, n_trials=n_trials)
    elapsed = time.time() - start

    print(f"\n===== {name} tuning (Optuna) =====")
    print("Search space:", param_dist)
    print("Optimized metric: F1")
    print(f"Trials: {n_trials}")
    print(f"Best CV F1: {study.best_value:.4f}")
    print("Best params:", study.best_params)
    print(f"Tuning time: {elapsed:.1f} s")

    return {k.replace("classifier__", ""): v for k, v in study.best_params.items()}


def run_xgboost(X_train, y_train, groups, cv):
    space = {
        "classifier__n_estimators": [100, 200, 300, 500],
        "classifier__max_depth": [3, 5, 7, 9],
        "classifier__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "classifier__subsample": [0.7, 0.85, 1.0],
        "classifier__colsample_bytree": [0.7, 0.85, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
    }

    def new_xgb(**params):
        return XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1, **params
        )

    best = tune_model_optuna("XGBoost", new_xgb, space, X_train, y_train, groups, cv)
    evaluate_cv("XGBoost tuned", new_xgb(**best), X_train, y_train, groups, cv)


def run_random_forest(X_train, y_train, groups, cv):
    space = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [10, 20, 30, None],
        "classifier__min_samples_leaf": [1, 2, 5],
        "classifier__max_features": ["sqrt", 0.3, 0.5],
    }

    def new_rf(**params):
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)

    best = tune_model_optuna("Random Forest", new_rf, space, X_train, y_train, groups, cv, n_trials=20)
    evaluate_cv("Random Forest tuned", new_rf(**best), X_train, y_train, groups, cv)


def run_baselines(X_train, y_train, groups, cv):
    evaluate_cv(
        "Logistic Regression baseline",
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        X_train, y_train, groups, cv,
    )
    evaluate_cv(
        "Random Forest baseline",
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        X_train, y_train, groups, cv,
    )
    evaluate_cv(
        "XGBoost baseline",
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
        X_train, y_train, groups, cv,
    )


def run_logreg(X_train, y_train, groups, cv):
    space = {
        "classifier__C": [0.01, 0.1, 1, 10, 100],
        "classifier__class_weight": [None, "balanced"],
    }

    def new_lr(**params):
        return LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **params)

    best = tune_model(
        "Logistic Regression", new_lr(), space, X_train, y_train, groups, cv, n_iter=10
    )
    evaluate_cv("Logistic Regression tuned", new_lr(**best), X_train, y_train, groups, cv)

def run_gap(X_train, y_train, groups, cv):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
    }
    for name, model in models.items():
        s = cross_validate(
            make_pipeline(model), X_train, y_train, groups=groups, cv=cv,
            scoring="f1", return_train_score=True, n_jobs=1,
        )
        tr, va = s["train_score"].mean(), s["test_score"].mean()
        print(f"{name}: train F1 {tr:.4f} | validation F1 {va:.4f} | gap {tr - va:.4f}")

def run_pca_lda(X_train, y_train, groups, cv):
    models = {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "XGBoost": lambda: XGBClassifier(
            random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
        ),
    }
    representations = {
        "original features": build_preprocessor,
        "PCA (95% variance)": build_pca_preprocessor,
        "LDA (1 component)": build_lda_preprocessor,
    }
    for model_name, new_model in models.items():
        for rep_name, builder in representations.items():
            evaluate_cv(
                f"{model_name} | {rep_name}",
                new_model(),
                X_train, y_train, groups, cv,
                preprocessor_builder=builder,
            )
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "xgb"
    X_train, y_train, groups, cv = get_training_setup()

    if which == "xgb":
        run_xgboost(X_train, y_train, groups, cv)
    elif which == "rf":
        run_random_forest(X_train, y_train, groups, cv)
    elif which == "base":
        run_baselines(X_train, y_train, groups, cv)
    elif which == "lr":
        run_logreg(X_train, y_train, groups, cv)
    elif which == "gap":
        run_gap(X_train, y_train, groups, cv)
    elif which == "pca":
        run_pca_lda(X_train, y_train, groups, cv)