import sys
from pathlib import Path

from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from classification.models import get_training_setup, evaluate_cv, RANDOM_STATE


def run_mlp_baseline(X_train, y_train, groups, cv):
    evaluate_cv(
        "MLP baseline",
        MLPClassifier(random_state=RANDOM_STATE),
        X_train, y_train, groups, cv,
    )


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "base"
    X_train, y_train, groups, cv = get_training_setup()

    if which == "base":
        run_mlp_baseline(X_train, y_train, groups, cv)
