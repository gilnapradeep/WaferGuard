
import numpy as np
import pandas as pd

from src.config import PROCESSED_DATA_DIR
from src.preprocessing import clean_label


def extract_features(wafer_map):
    wafer = np.asarray(wafer_map)

    if wafer.ndim != 2 or wafer.size == 0:
        raise ValueError("Invalid wafer map")

    height, width = wafer.shape

    background = wafer == 0
    normal = wafer == 1
    defect = wafer == 2

    total_cells = wafer.size

    background_count = int(background.sum())
    normal_count = int(normal.sum())
    defect_count = int(defect.sum())

    occupied = normal_count + defect_count

    y1 = height // 4
    y2 = max(y1 + 1, 3 * height // 4)
    x1 = width // 4
    x2 = max(x1 + 1, 3 * width // 4)

    center_defects = int(defect[y1:y2, x1:x2].sum())

    edge_mask = np.ones((height, width), dtype=bool)
    edge_mask[y1:y2, x1:x2] = False

    edge_defects = int(defect[edge_mask].sum())

    coordinates = np.argwhere(defect)

    if len(coordinates):
        centroid_y = coordinates[:, 0].mean() / height
        centroid_x = coordinates[:, 1].mean() / width
    else:
        centroid_y = 0.0
        centroid_x = 0.0

    mid_y = height // 2
    mid_x = width // 2

    return {
        "height": height,
        "width": width,
        "total_cells": total_cells,
        "background_count": background_count,
        "normal_die_count": normal_count,
        "defect_die_count": defect_count,
        "occupied_die_count": occupied,
        "defect_ratio": defect_count / occupied if occupied else 0,
        "occupancy_ratio": occupied / total_cells,
        "center_defect_count": center_defects,
        "edge_defect_count": edge_defects,
        "center_defect_ratio": center_defects / max(defect_count, 1),
        "edge_defect_ratio": edge_defects / max(defect_count, 1),
        "defect_centroid_x": centroid_x,
        "defect_centroid_y": centroid_y,
        "top_left_defects": int(defect[:mid_y, :mid_x].sum()),
        "top_right_defects": int(defect[:mid_y, mid_x:].sum()),
        "bottom_left_defects": int(defect[mid_y:, :mid_x].sum()),
        "bottom_right_defects": int(defect[mid_y:, mid_x:].sum()),
    }


def build_feature_dataset(df, max_records=None):
    print("\nStarting feature extraction...")

    if max_records is not None:
        df = df.head(max_records)

    records = []
    total = len(df)

    for index, row in enumerate(df.itertuples(index=False)):
        try:
            features = extract_features(row.waferMap)

            features["failure_type"] = row.clean_failure_type
            features["split_label"] = clean_label(
                row.trianTestLabel
            )
            features["source_index"] = row.source_index

            records.append(features)

        except (ValueError, TypeError) as error:
            print(f"Skipping record {index}: {error}")

        if (index + 1) % 10000 == 0:
            print(f"Processed {index + 1:,}/{total:,}")

    feature_df = pd.DataFrame(records)

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = PROCESSED_DATA_DIR / "wafer_features.csv"
    feature_df.to_csv(output_path, index=False)

    print("\nFeature extraction completed!")
    print("Feature dataset shape:", feature_df.shape)
    print("\nSplit distribution:")
    print(feature_df["split_label"].value_counts())
    print("\nClass distribution:")
    print(feature_df["failure_type"].value_counts())
    print("\nSaved to:", output_path)

    return feature_df


if __name__ == "__main__":
    from src.data_loader import load_dataset
    from src.preprocessing import run_preprocessing

    raw_df = load_dataset()
    cleaned_df = run_preprocessing(raw_df)

    # None means process all labeled, valid wafer maps.
    feature_df = build_feature_dataset(
        cleaned_df,
        max_records=None
    )
