
import numpy as np
import pandas as pd

from collections import Counter
from src.data_loader import load_dataset
from src.config import REPORTS_DIR


def audit_dataset(df):
    print("\nWAFERGUARD QUICK DATASET AUDIT")

    print("\nDataset shape:", df.shape)
    print("Columns:", df.columns.tolist())

    print("\nFailure type distribution (sample):")

    sample = df.head(10000)

    def get_label(value):
        while isinstance(value, (np.ndarray, list, tuple)):
            if len(value) == 0:
                return "unlabeled"
            value = (
                value.flat[0]
                if isinstance(value, np.ndarray)
                else value[0]
            )

        if value is None or pd.isna(value):
            return "unlabeled"

        return str(value).strip()

    labels = sample["failureType"].map(get_label)
    print(labels.value_counts())

    print("\nPixel values (sample):")

    pixel_counts = Counter()

    for wafer in sample["waferMap"]:
        array = np.asarray(wafer)

        values, counts = np.unique(
            array, return_counts=True
        )

        for value, count in zip(values, counts):
            pixel_counts[int(value)] += int(count)

    print(dict(pixel_counts))

    print("\nWafer map dimensions:")
    print(
        sample["waferMap"]
        .map(lambda x: np.asarray(x).shape)
        .value_counts()
        .head(10)
    )

    print("\nOriginal train/test column sample:")
    print(
        sample["trianTestLabel"]
        .map(get_label)
        .value_counts()
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "failure_type": labels.value_counts().index,
        "count": labels.value_counts().values
    }).to_csv(
        REPORTS_DIR / "audit_sample_labels.csv",
        index=False
    )

    print("\nQuick audit completed.")


if __name__ == "__main__":
    df = load_dataset()
    audit_dataset(df)
