
import numpy as np
import pandas as pd

from pathlib import Path
from src.data_loader import load_dataset
from src.preprocessing import clean_label, validate_wafer_map
from src.cnn_data import CLASSES


OUTPUT_DIR = Path("data/samples")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def export_samples():
    df = load_dataset()

    exported = []
    found = set()

    wafer_maps = df["waferMap"].values
    failure_types = df["failureType"].values
    splits = df["trianTestLabel"].values

    print("\nExporting real official test samples...")

    for index in range(len(df)):
        label = clean_label(failure_types[index])
        split = clean_label(splits[index])

        # Use only official test records.
        if split != "Test":
            continue

        if label not in CLASSES or label in found:
            continue

        wafer = wafer_maps[index]

        if not validate_wafer_map(wafer):
            continue

        wafer = np.asarray(wafer, dtype=np.uint8)

        filename = f"{label.lower().replace('-', '_')}_real_test.npy"
        output_path = OUTPUT_DIR / filename

        np.save(output_path, wafer)

        exported.append({
            "filename": filename,
            "defect_class": label,
            "source_split": "Test",
            "source_index": index,
            "height": wafer.shape[0],
            "width": wafer.shape[1]
        })

        found.add(label)

        print(f"Exported: {filename} | Shape: {wafer.shape}")

        if len(found) == len(CLASSES):
            break

    if exported:
        report = pd.DataFrame(exported)
        report.to_csv(
            OUTPUT_DIR / "real_sample_metadata.csv",
            index=False
        )

    missing = set(CLASSES) - found

    print("\n========== EXPORT SUMMARY ==========")
    print("Samples exported:", len(exported))
    print("Classes found:", sorted(found))
    print("Missing classes:", sorted(missing))
    print("Output directory:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    export_samples()
