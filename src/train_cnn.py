
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint
)

from src.cnn_data import prepare_cnn_data, CLASSES
from src.cnn_model import build_cnn


MODEL_DIR = Path("models")
REPORT_DIR = Path("outputs/reports")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    X_train, X_test, y_train, y_test = prepare_cnn_data(
        max_per_class=5000
    )

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Training or testing data is empty.")

    # Only use classes present in training and testing.
    present_classes = np.unique(y_train)

    missing_test_classes = set(np.unique(y_test)) - set(present_classes)

    if missing_test_classes:
        raise ValueError(
            f"Test classes missing in training: {missing_test_classes}"
        )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_train
    )

    class_weights = {
        int(label): float(weight)
        for label, weight in zip(present_classes, weights)
    }

    model = build_cnn(
        input_shape=(64, 64, 1),
        num_classes=len(CLASSES)
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            MODEL_DIR / "waferguard_cnn.keras",
            monitor="val_loss",
            save_best_only=True
        )
    ]

    print("\nStarting CNN training...")

    history = model.fit(
        X_train,
        y_train,
        validation_split=0.15,
        epochs=15,
        batch_size=16,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    print("\nEvaluating CNN...")

    predictions = np.argmax(
        model.predict(X_test, batch_size=16),
        axis=1
    )

    accuracy = accuracy_score(y_test, predictions)

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))

    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(CLASSES)),
        target_names=CLASSES,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        REPORT_DIR / "cnn_classification_report.csv"
    )

    pd.DataFrame(
        confusion_matrix(
            y_test,
            predictions,
            labels=np.arange(len(CLASSES))
        ),
        index=CLASSES,
        columns=CLASSES
    ).to_csv(
        REPORT_DIR / "cnn_confusion_matrix.csv"
    )

    pd.DataFrame(history.history).to_csv(
        REPORT_DIR / "cnn_training_history.csv",
        index=False
    )

    model.save(MODEL_DIR / "waferguard_cnn_final.keras")

    print("\nCNN training completed.")
    print("Saved model:", MODEL_DIR / "waferguard_cnn_final.keras")


if __name__ == "__main__":
    main()
