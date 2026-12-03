
import numpy as np
import pandas as pd

from collections import Counter
from pathlib import Path

from src.data_loader import load_dataset
from src.config import REPORTS_DIR


def normalize_label(value):

    if isinstance(value, np.ndarray):
        if value.size == 0:
            return "unlabeled"

        value = value.flatten()[0]

    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return "unlabeled"

        value = value[0]

    if value is None:
        return "unlabeled"

    try:
        if pd.isna(value):
            return "unlabeled"
    except (ValueError, TypeError):
        pass

    return str(value).strip()


def get_wafer_shape(wafer_map):

    try:
        array = np.asarray(wafer_map)

        if array.ndim == 2:
            return f"{array.shape[0]}x{array.shape[1]}"

        return f"Invalid dimensions: {array.ndim}"

    except (ValueError, TypeError):
        return "Invalid map"


def validate_dataset(df):

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("          WAFERGUARD DATASET VALIDATION")
    print("=" * 60)

    # 1. Dataset dimensions
    print("\n1. DATASET OVERVIEW")

    print("Total records:", len(df))
    print("Total columns:", len(df.columns))
    print("Dataset shape:", df.shape)

    # 2. Column validation
    print("\n2. COLUMN INFORMATION")

    print(df.columns.tolist())

    required_columns = [
        "waferMap",
        "failureType",
        "trianTestLabel",
        "lotName",
        "waferIndex",
        "dieSize"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # 3. Missing values
    print("\n3. MISSING VALUE ANALYSIS")

    missing_values = df.isnull().sum()

    print(missing_values)

    missing_values.rename_axis(
        "column"
    ).to_csv(
        REPORTS_DIR / "missing_values.csv",
        header=["missing_count"]
    )

    # 4. Duplicate wafer identifiers
    print("\n4. DUPLICATE IDENTIFIER ANALYSIS")

    duplicate_count = df.duplicated(
        subset=["lotName", "waferIndex"]
    ).sum()

    print("Duplicate lot/wafer identifiers:", duplicate_count)

    # 5. Defect class distribution
    print("\n5. FAILURE TYPE DISTRIBUTION")

    labels = df["failureType"].map(normalize_label)

    class_counts = labels.value_counts(dropna=False)

    print(class_counts)

    class_counts.rename_axis(
        "failure_type"
    ).to_csv(
        REPORTS_DIR / "defect_class_distribution.csv",
        header=["count"]
    )

    # 6. Labeled and unlabeled records
    print("\n6. LABEL ANALYSIS")

    unlabeled_count = (labels == "unlabeled").sum()

    labeled_count = len(df) - unlabeled_count

    print("Labeled records:", labeled_count)
    print("Unlabeled records:", unlabeled_count)

    # 7. Wafer map dimensions
    print("\n7. WAFER MAP DIMENSIONS")

    # Sample up to 10,000 records to avoid
    # unnecessarily expensive full-dataset processing.
    sample_maps = df["waferMap"].head(10000)

    dimensions = Counter(
        get_wafer_shape(wafer_map)
        for wafer_map in sample_maps
    )

    print("Dimensions from first 10,000 records:")

    for shape, count in dimensions.most_common(15):
        print(f"{shape}: {count}")

    pd.Series(dimensions).to_csv(
        REPORTS_DIR / "wafer_dimensions_sample.csv",
        header=["count"]
    )

    # 8. Train/test label distribution
    print("\n8. TRAIN/TEST DISTRIBUTION")

    split_counts = (
        df["trianTestLabel"]
        .map(normalize_label)
        .value_counts()
    )

    print(split_counts)

    split_counts.to_csv(
        REPORTS_DIR / "train_test_distribution.csv",
        header=["count"]
    )

    # 9. Final report
    print("\n9. VALIDATION SUMMARY")

    print("Dataset records:", len(df))
    print("Dataset columns:", len(df.columns))
    print("Labeled records:", labeled_count)
    print("Unlabeled records:", unlabeled_count)
    print("Duplicate identifiers:", duplicate_count)

    print("\nReports saved to:")
    print(REPORTS_DIR)

    print("\nDATASET VALIDATION COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":

    dataframe = load_dataset()

    validate_dataset(dataframe)
