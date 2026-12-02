import sys
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from classification.preprocessing import NUMERICAL_FEATURES as NUM, CATEGORICAL_FEATURES as CAT, build_preprocessor

OUTPUT_FILE = PROJECT_ROOT / "outputs" / "classification_feature_review.txt"

# Final feature set, minus or plus one reviewed column at a time
VARIANTS = {
    "final features": (NUM, CAT),
    "without Company": (NUM, [c for c in CAT if c != "Company"]),
    "+ TotalOfSpecialRequests": (NUM + ["TotalOfSpecialRequests"], CAT),
    "+ RequiredCarParkingSpaces": (NUM + ["RequiredCarParkingSpaces"], CAT),
    "+ DepositType": (NUM, CAT + ["DepositType"]),
}


def main():
    df = load_data()
    X_train, _, y_train, _ = split_classification_data(df)

    # Same training rows, groups and folds for every variant, so only the columns differ
    groups = pd.util.hash_pandas_object(X_train, index=False)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    lines = ["Logistic Regression, 5-fold grouped CV on the training set"]
    for name, (num, cat) in VARIANTS.items():
        model = Pipeline([
            ("preprocessor", build_preprocessor(num, cat)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ])
        scores = cross_validate(
            model, df.loc[X_train.index, num + cat], y_train, groups=groups, cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"},
        )
        lines.append(
            f"{name:28s} ROC-AUC {scores['test_roc_auc'].mean():.4f} "
            f"(std {scores['test_roc_auc'].std():.4f})  "
            f"PR-AUC {scores['test_pr_auc'].mean():.4f}  F1 {scores['test_f1'].mean():.4f}"
        )
        print(lines[-1])

    OUTPUT_FILE.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
