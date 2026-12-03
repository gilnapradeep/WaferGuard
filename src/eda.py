
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from matplotlib.colors import ListedColormap
from pathlib import Path

from src.data_loader import load_dataset
from src.data_validation import normalize_label
from src.config import (
    FIGURES_DIR,
    REPORTS_DIR,
    RANDOM_STATE
)


# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

sns.set_theme(style="whitegrid")

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZE = 10000
RANDOM_SEED = RANDOM_STATE


# ---------------------------------------
# 1. PREPARE LABELS
# ---------------------------------------

def prepare_labels(df):

    labels = df["failureType"].map(normalize_label)

    return labels


# ---------------------------------------
# 2. DEFECT CLASS DISTRIBUTION
# ---------------------------------------

def plot_defect_distribution(labels):

    counts = labels.value_counts()

    plt.figure(figsize=(12, 6))

    ax = sns.barplot(
        x=counts.index,
        y=counts.values
    )

    plt.title(
        "Wafer Defect Class Distribution",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Defect Category")
    plt.ylabel("Number of Wafer Maps")

    plt.xticks(rotation=35, ha="right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", fontsize=8)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "defect_class_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    counts.rename_axis("failure_type").to_csv(
        REPORTS_DIR / "eda_defect_distribution.csv",
        header=["count"]
    )

    print("Defect distribution chart generated.")


# ---------------------------------------
# 3. LABELED VS UNLABELED
# ---------------------------------------

def plot_label_distribution(labels):

    unlabeled = (labels == "unlabeled").sum()

    labeled = len(labels) - unlabeled

    values = pd.Series({
        "Labeled": labeled,
        "Unlabeled": unlabeled
    })

    plt.figure(figsize=(8, 6))

    plt.pie(
        values.values,
        labels=values.index,
        autopct="%1.2f%%",
        startangle=90
    )

    plt.title("Labeled vs Unlabeled Wafer Maps")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "labeled_vs_unlabeled.png",
        dpi=300
    )

    plt.close()

    values.rename_axis("label_status").to_csv(
        REPORTS_DIR / "label_distribution.csv",
        header=["count"]
    )

    print("Label distribution chart generated.")


# ---------------------------------------
# 4. TRAIN / TEST DISTRIBUTION
# ---------------------------------------

def plot_train_test_distribution(df):

    split_column = "trianTestLabel"

    split_labels = df[split_column].map(normalize_label)

    counts = split_labels.value_counts()

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x=counts.index,
        y=counts.values
    )

    plt.title("Original Train/Test Distribution")

    plt.xlabel("Dataset Split")
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "train_test_distribution.png",
        dpi=300
    )

    plt.close()

    counts.rename_axis("split").to_csv(
        REPORTS_DIR / "eda_train_test_distribution.csv",
        header=["count"]
    )

    print("Train/test distribution chart generated.")


# ---------------------------------------
# 5. WAFER MAP DIMENSIONS
# ---------------------------------------

def get_dimensions(wafer_map):

    try:
        array = np.asarray(wafer_map)

        if array.ndim == 2:
            return f"{array.shape[0]}x{array.shape[1]}"

    except (ValueError, TypeError):
        pass

    return "Invalid"


def plot_wafer_dimensions(df):

    dimensions = df["waferMap"].head(
        SAMPLE_SIZE
    ).map(get_dimensions)

    counts = dimensions.value_counts().head(15)

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=counts.index,
        y=counts.values
    )

    plt.title(
        f"Wafer Map Dimensions (First {SAMPLE_SIZE:,} Records)"
    )

    plt.xlabel("Wafer Map Dimensions")
    plt.ylabel("Frequency")

    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "wafer_dimensions.png",
        dpi=300
    )

    plt.close()

    counts.rename_axis("dimensions").to_csv(
        REPORTS_DIR / "eda_wafer_dimensions.csv",
        header=["count"]
    )

    print("Wafer dimensions chart generated.")


# ---------------------------------------
# 6. DIE SIZE DISTRIBUTION
# ---------------------------------------

def plot_die_size_distribution(df):

    die_sizes = pd.to_numeric(
        df["dieSize"],
        errors="coerce"
    ).dropna()

    plt.figure(figsize=(10, 6))

    sns.histplot(
        die_sizes,
        bins=50,
        kde=True
    )

    plt.title("Wafer Die Size Distribution")

    plt.xlabel("Die Size")
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "die_size_distribution.png",
        dpi=300
    )

    plt.close()

    print("Die size distribution chart generated.")


# ---------------------------------------
# 7. SAMPLE WAFER MAP VISUALIZATION
# ---------------------------------------

def plot_sample_wafer_maps(df, labels):

    target_classes = [
        "Center",
        "Donut",
        "Edge-Loc",
        "Edge-Ring",
        "Loc",
        "Near-full",
        "Random",
        "Scratch",
        "none"
    ]

    fig, axes = plt.subplots(
        3, 3,
        figsize=(12, 12)
    )

    axes = axes.flatten()

    cmap = ListedColormap([
        "black",
        "green",
        "red"
    ])

    for ax, defect_class in zip(axes, target_classes):

        matching_indices = np.flatnonzero(
            labels.to_numpy() == defect_class
        )

        if len(matching_indices) == 0:

            ax.set_title(
                f"{defect_class}\nNo sample available"
            )

            ax.axis("off")
            continue

        selected_index = matching_indices[0]

        wafer_map = np.asarray(
            df["waferMap"].iloc[selected_index]
        )

        if wafer_map.ndim != 2:

            ax.set_title(defect_class + "\nInvalid map")
            ax.axis("off")
            continue

        ax.imshow(
            wafer_map,
            cmap=cmap,
            vmin=0,
            vmax=2,
            interpolation="nearest"
        )

        ax.set_title(
            f"{defect_class}\nIndex: {selected_index}"
        )

        ax.axis("off")

    fig.suptitle(
        "WM-811K Wafer Defect Pattern Samples",
        fontsize=17,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "wafer_defect_samples.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Wafer defect sample visualization generated.")


# ---------------------------------------
# 8. SUMMARY REPORT
# ---------------------------------------

def generate_summary(df, labels):

    total = len(df)

    unlabeled = int((labels == "unlabeled").sum())

    labeled = total - unlabeled

    class_counts = labels.value_counts()

    summary = {
        "metric": [
            "Total wafer maps",
            "Labeled wafer maps",
            "Unlabeled wafer maps",
            "Number of defect categories including none",
            "Number of unique wafer-map shapes in sample"
        ],
        "value": [
            total,
            labeled,
            unlabeled,
            len(class_counts[class_counts.index != "unlabeled"]),
            df["waferMap"].head(SAMPLE_SIZE)
              .map(get_dimensions).nunique()
        ]
    }

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        REPORTS_DIR / "eda_summary.csv",
        index=False
    )

    print("\nEDA SUMMARY")
    print(summary_df.to_string(index=False))


# ---------------------------------------
# 9. MAIN EXECUTION
# ---------------------------------------

def run_eda():

    print("\n" + "=" * 55)
    print("       WAFERGUARD EXPLORATORY DATA ANALYSIS")
    print("=" * 55)

    df = load_dataset()

    print("\nPreparing failure labels...")

    labels = prepare_labels(df)

    print("\nGenerating EDA visualizations...")

    plot_defect_distribution(labels)

    plot_label_distribution(labels)

    plot_train_test_distribution(df)

    plot_wafer_dimensions(df)

    plot_die_size_distribution(df)

    plot_sample_wafer_maps(df, labels)

    generate_summary(df, labels)

    print("\n" + "=" * 55)
    print("WAFERGUARD EDA COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print("\nFigures saved to:", FIGURES_DIR)
    print("Reports saved to:", REPORTS_DIR)


if __name__ == "__main__":

    run_eda()
