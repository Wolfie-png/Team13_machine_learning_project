import sys
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from preprocessing.classification_loader import load_data
from classification.split_data import split_classification_data
from classification.preprocessing import build_lda_preprocessor

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "classification_lda"


def main():
    X_train, _, y_train, _ = split_classification_data(load_data())

    # LDA uses the labels, so it is fitted on the training data only
    scores = build_lda_preprocessor().fit_transform(X_train, y_train).ravel()
    print("\nLDA output: 1 column for", len(scores), "training rows")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for label, name in [(0, "Not canceled"), (1, "Canceled")]:
        plt.hist(scores[y_train.to_numpy() == label], bins=60, alpha=0.5, label=name)
    plt.xlabel("LDA component (LD1)")
    plt.ylabel("Number of bookings")
    plt.title("Training bookings projected onto the LDA component")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "lda_class_separation.png", dpi=300)


if __name__ == "__main__":
    main()
