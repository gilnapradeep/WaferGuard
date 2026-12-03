
import numpy as np
from collections import Counter
from tensorflow.keras.utils import pad_sequences

from src.data_loader import load_dataset
from src.preprocessing import clean_label


CLASSES = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring",
    "Loc", "Near-full", "Random", "Scratch", "none"
]

IMAGE_SIZE = 64


def resize_wafer(wafer, size=IMAGE_SIZE):
    wafer = np.asarray(wafer, dtype=np.float32)

    if wafer.ndim != 2 or wafer.size == 0:
        raise ValueError("Invalid wafer map")

    # Nearest-neighbor resizing preserves categorical pixel values.
    y_indices = np.linspace(
        0, wafer.shape[0] - 1, size
    ).astype(int)

    x_indices = np.linspace(
        0, wafer.shape[1] - 1, size
    ).astype(int)

    resized = wafer[np.ix_(y_indices, x_indices)]

    return resized / 2.0


def prepare_cnn_data(max_per_class=5000):
    df = load_dataset()

    print("\nPreparing CNN dataset...")

    # Extract simple labels and official splits.
    labels = df["failureType"].map(clean_label)
    splits = df["trianTestLabel"].map(clean_label)

    train_indices = []
    test_indices = []

    counts = Counter()

    # Limit records per class to control memory.
    # Selection is deterministic and preserves the official split.
    for index in range(len(df)):
        label = labels.iloc[index]
        split = splits.iloc[index]

        if label not in CLASSES:
            continue

        if split not in ("Training", "Test"):
            continue

        if counts[(label, split)] >= max_per_class:
            continue

        if split == "Training":
            train_indices.append(index)
        else:
            test_indices.append(index)

        counts[(label, split)] += 1

    print("Training maps:", len(train_indices))
    print("Testing maps:", len(test_indices))

    class_to_index = {
        label: i for i, label in enumerate(CLASSES)
    }

    def build_arrays(indices):
        X, y = [], []

        for i, index in enumerate(indices):
            wafer = df.iloc[index]["waferMap"]

            try:
                image = resize_wafer(wafer)

                label = class_to_index[labels.iloc[index]]

                X.append(image)
                y.append(label)

            except (ValueError, TypeError):
                continue

            if (i + 1) % 2000 == 0:
                print(f"Prepared {i + 1:,}/{len(indices):,}")

        X = np.asarray(X, dtype=np.float32)
        X = X[..., np.newaxis]

        y = np.asarray(y, dtype=np.int32)

        return X, y

    X_train, y_train = build_arrays(train_indices)
    X_test, y_test = build_arrays(test_indices)

    print("\nTraining shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    return X_train, X_test, y_train, y_test
