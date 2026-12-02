import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from classification.preprocessing import build_preprocessor

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification_pca"


def main():
    X_train, _, _, _ = split_classification_data(load_data())

    # Fit on the training data only, the test set stays untouched
    X = build_preprocessor().set_params(sparse_threshold=0).fit_transform(X_train)
    cumulative = np.cumsum(PCA(random_state=42).fit(X).explained_variance_ratio_)

    print("\nEncoded features:", X.shape[1])
    for target in [0.90, 0.95, 0.99]:
        print(f"{target:.0%} variance -> {np.argmax(cumulative >= target) + 1} components")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.plot(range(1, len(cumulative) + 1), cumulative)
    plt.axhline(0.95, color="red", linestyle="--", label="95% variance")
    plt.xlabel("Number of components")
    plt.ylabel("Cumulative explained variance")
    plt.title("PCA explained variance (training set)")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "pca_explained_variance.png", dpi=300)


if __name__ == "__main__":
    main()
