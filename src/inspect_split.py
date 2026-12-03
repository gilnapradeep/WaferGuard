
import numpy as np
import pandas as pd

from src.data_loader import load_dataset
from src.preprocessing import clean_label


def main():
    df = load_dataset()

    print("\nOriginal train/test label distribution:")

    split_labels = df["trianTestLabel"].map(clean_label)

    print(split_labels.value_counts(dropna=False))

    print("\nSplit distribution by failure type:")

    failure_labels = df["failureType"].map(clean_label)

    summary = pd.crosstab(
        failure_labels,
        split_labels
    )

    print(summary)

    print("\nFirst 15 original split values:")

    for value in df["trianTestLabel"].head(15):
        print(repr(value))


if __name__ == "__main__":
    main()
