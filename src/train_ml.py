
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier

from src.config import RANDOM_STATE, PROCESSED_DATA_DIR


MODEL_DIR = Path("models")
REPORT_DIR = Path("outputs/reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    path = PROCESSED_DATA_DIR / "wafer_features.csv"

    if not path.exists():
        raise FileNotFoundError(
            "Run feature engineering first."
        )

    df = pd.read_csv(path)

    required = {
        "failure_type",
        "split_label",
        "source_index"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            "Feature file is missing required columns. "
            "Regenerate it using the updated feature_engineering.py."
        )

    return df


def prepare_data(df):
    # Use only the dataset's official Training and Test records.
    train_df = df[df["split_label"] == "Training"].copy()
    test_df = df[df["split_label"] == "Test"].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Training or Test split is empty. "
            "Check split_label values."
        )

    feature_columns = [
        col for col in df.columns
        if col not in [
            "failure_type",
            "split_label",
            "source_index"
        ]
    ]

    X_train = train_df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    X_test = test_df[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    # Fit imputation values using training data only.
    medians = X_train.median()
    X_train = X_train.fillna(medians)
    X_test = X_test.fillna(medians)

    y_train_text = train_df["failure_type"].astype(str)
    y_test_text = test_df["failure_type"].astype(str)

    # Encode labels using training classes.
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(y_train_text)

    unknown = set(y_test_text) - set(encoder.classes_)

    if unknown:
        raise ValueError(
            f"Test contains classes absent from training: {unknown}"
        )

    y_test = encoder.transform(y_test_text)

    print("\nTraining class distribution:")
    print(y_train_text.value_counts())

    print("\nTest class distribution:")
    print(y_test_text.value_counts())

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        encoder,
        scaler,
        medians,
        feature_columns
    )


def evaluate(name, model, X_test, y_test, encoder):
    predictions = model.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),
        "precision_macro": precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "recall_macro": recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "f1_macro": f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        ),
        "f1_weighted": f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )
    }

    print(f"\n{name} results")
    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric}: {value:.4f}")

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR /
        f"{name.lower().replace(' ', '_')}_report.csv"
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(encoder.classes_))
    )

    pd.DataFrame(
        matrix,
        index=encoder.classes_,
        columns=encoder.classes_
    ).to_csv(
        REPORT_DIR /
        f"{name.lower().replace(' ', '_')}_confusion_matrix.csv"
    )

    return metrics


def main():
    print("Loading WaferGuard feature dataset...")
    df = load_data()

    (
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        encoder,
        scaler,
        medians,
        feature_columns
    ) = prepare_data(df)

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", len(feature_columns))
    print("Classes:", len(encoder.classes_))

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train
    )

    models = [
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE,
                n_jobs=2
            ),
            X_train,
            X_test,
            None
        ),
        (
            "Linear SVM",
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE
            ),
            X_train_scaled,
            X_test_scaled,
            None
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=100,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=len(encoder.classes_),
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=2,
                random_state=RANDOM_STATE
            ),
            X_train,
            X_test,
            sample_weights
        )
    ]

    results = []

    for name, model, train_X, test_X, weights in models:
        print(f"\nTraining {name}...")

        if weights is None:
            model.fit(train_X, y_train)
        else:
            model.fit(
                train_X,
                y_train,
                sample_weight=weights
            )

        metrics = evaluate(
            name, model, test_X, y_test, encoder
        )

        results.append(metrics)

        joblib.dump(
            model,
            MODEL_DIR /
            f"{name.lower().replace(' ', '_')}.joblib"
        )

        print(f"{name} model saved.")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    # Select model by macro F1.
    best_index = results_df["f1_macro"].idxmax()
    best_name = results_df.loc[best_index, "model"]

    best_model = next(
        item[1] for item in models
        if item[0] == best_name
    )

    joblib.dump(best_model, MODEL_DIR / "best_model.joblib")
    joblib.dump(encoder, MODEL_DIR / "label_encoder.joblib")
    joblib.dump(scaler, MODEL_DIR / "feature_scaler.joblib")
    joblib.dump(medians, MODEL_DIR / "feature_medians.joblib")

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    print("\nBest model:", best_name)
    print(
        "Best macro F1:",
        round(results_df.loc[best_index, "f1_macro"], 4)
    )


if __name__ == "__main__":
    main()
