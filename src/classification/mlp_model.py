import sys
from pathlib import Path

from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from classification.models import (
    get_training_setup,
    evaluate_cv,
    tune_model_optuna,
    RANDOM_STATE,
)

# Optuna can only store simple values, so each layer layout gets a text name
LAYERS = {"64": (64,), "128": (128,), "64-32": (64, 32), "128-64": (128, 64)}


def run_mlp_baseline(X_train, y_train, groups, cv):
    evaluate_cv(
        "MLP baseline",
        MLPClassifier(random_state=RANDOM_STATE),
        X_train, y_train, groups, cv,
    )


def new_mlp(layers="128", **params):
    return MLPClassifier(
        hidden_layer_sizes=LAYERS[layers],
        early_stopping=True,
        max_iter=300,
        random_state=RANDOM_STATE,
        **params,
    )


def run_mlp_tuning(X_train, y_train, groups, cv):
    space = {
        "classifier__layers": list(LAYERS),
        "classifier__alpha": [0.0001, 0.001, 0.01, 0.1],
        "classifier__learning_rate_init": [0.0005, 0.001, 0.005],
        "classifier__batch_size": [64, 200, 512],
    }
    best = tune_model_optuna("MLP", new_mlp, space, X_train, y_train, groups, cv, n_trials=20)
    evaluate_cv("MLP tuned", new_mlp(**best), X_train, y_train, groups, cv)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "base"
    X_train, y_train, groups, cv = get_training_setup()

    if which == "base":
        run_mlp_baseline(X_train, y_train, groups, cv)
    elif which == "tune":
        run_mlp_tuning(X_train, y_train, groups, cv)
