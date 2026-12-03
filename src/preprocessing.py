
import numpy as np
import pandas as pd

from src.config import DEFECT_CLASSES, PROCESSED_DATA_DIR


def extract_scalar(value):
    while isinstance(value, (np.ndarray, list, tuple)):
        if len(value) == 0:
            return None

        if isinstance(value, np.ndarray):
            value = value.flat[0]
        else:
            value = value[0]

    return value


def clean_label(value):
    value = extract_scalar(value)

    if value is None:
        return "unlabeled"

    try:
        if pd.isna(value):
            return "unlabeled"
    except (ValueError, TypeError):
        pass

    label = str(value).strip()

    if label.lower() in ("nan", "none", ""):
        return "unlabeled" if label.lower() != "none" else "none"

    label = label.replace("_", "-")

    mapping = {
        "nearfull": "Near-full",
        "near-full": "Near-full",
        "edge-loc": "Edge-Loc",
        "edge-ring": "Edge-Ring",
        "center": "Center",
        "donut": "Donut",
        "loc": "Loc",
        "random": "Random",
        "scratch": "Scratch",
        "none": "none",
    }

    return mapping.get(label.lower(), label)


def clean_dataset(df):
    print("\nStarting preprocessing...")

    # Keep the original train/test column.
    data = df.copy()

    data["clean_failure_type"] = (
        data["failureType"].map(clean_label)
    )

    unlabeled_count = (
        data["clean_failure_type"] == "unlabeled"
    ).sum()

    valid_classes = set(DEFECT_CLASSES)

    # Retain recognized classes only.
    data = data[
        data["clean_failure_type"].isin(valid_classes)
    ]

    print("Original records:", len(df))
    print("Unlabeled records excluded:", unlabeled_count)
    print("Recognized labeled records:", len(data))

    data = data.reset_index(names="source_index")

    return data


def validate_wafer_map(wafer_map):
    try:
        array = np.asarray(wafer_map)

        return (
            array.ndim == 2
            and array.size > 0
            and np.issubdtype(array.dtype, np.number)
            and np.isfinite(array).all()
            and np.isin(array, [0, 1, 2]).all()
        )

    except (ValueError, TypeError):
        return False


def prepare_wafer_maps(df):
    print("\nValidating wafer maps...")

    valid_mask = df["waferMap"].map(validate_wafer_map)

    valid_data = df.loc[valid_mask]

    print("Valid maps:", len(valid_data))
    print("Invalid maps:", (~valid_mask).sum())

    return valid_data.reset_index(drop=True)


def run_preprocessing(df):
    cleaned_data = clean_dataset(df)
    valid_data = prepare_wafer_maps(cleaned_data)

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save metadata without duplicating large wafer maps.
    metadata = valid_data.drop(columns=["waferMap"])

    metadata.to_pickle(
        PROCESSED_DATA_DIR / "cleaned_wafer_metadata.pkl"
    )

    print("\nPreprocessing completed.")
    print("Final records:", len(valid_data))

    return valid_data


if __name__ == "__main__":
    from src.data_loader import load_dataset

    df = load_dataset()
    processed_df = run_preprocessing(df)
