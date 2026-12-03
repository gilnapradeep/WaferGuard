
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from src.cnn_data import CLASSES, resize_wafer


# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="WaferGuard | AI Defect Detection",
    page_icon="🔬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "waferguard_cnn_final.keras"
SAMPLES_DIR = BASE_DIR / "data" / "samples"
METADATA_PATH = SAMPLES_DIR / "real_sample_metadata.csv"
REPORT_PATH = BASE_DIR / "outputs" / "reports" / "cnn_classification_report.csv"
CONFUSION_PATH = BASE_DIR / "outputs" / "reports" / "cnn_confusion_matrix.csv"


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_sample_metadata():
    if METADATA_PATH.exists():
        return pd.read_csv(METADATA_PATH)
    return pd.DataFrame()


@st.cache_data
def load_evaluation_report():
    if REPORT_PATH.exists():
        return pd.read_csv(REPORT_PATH, index_col=0)
    return pd.DataFrame()


@st.cache_data
def load_confusion_matrix():
    if CONFUSION_PATH.exists():
        return pd.read_csv(CONFUSION_PATH, index_col=0)
    return pd.DataFrame()


# ==================================================
# VALIDATION AND PREDICTION
# ==================================================

def validate_wafer(wafer):
    wafer = np.asarray(wafer)

    if wafer.ndim != 2 or wafer.size == 0:
        raise ValueError("Input must be a non-empty 2D wafer map.")

    if not np.issubdtype(wafer.dtype, np.number):
        raise ValueError("Wafer map must contain numeric values.")

    if not np.isfinite(wafer).all():
        raise ValueError("Wafer map contains invalid values.")

    if not np.isin(wafer, [0, 1, 2]).all():
        raise ValueError("Allowed pixel values are 0, 1, and 2.")

    return wafer


def predict_wafer(model, wafer):
    image = resize_wafer(wafer)

    image = image[np.newaxis, ..., np.newaxis]

    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(probabilities))

    return CLASSES[predicted_index], probabilities


# ==================================================
# HEADER
# ==================================================

st.title("🔬 WaferGuard")

st.subheader("AI-Powered Semiconductor Wafer Defect Detection")

st.write(
    "An intelligent wafer defect classification system "
    "using Deep Learning and Convolutional Neural Networks."
)

st.divider()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("WaferGuard")

st.sidebar.write("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Wafer Analysis",
        "Model Performance",
        "About WaferGuard"
    ]
)


# ==================================================
# LOAD MODEL
# ==================================================

try:
    if not MODEL_PATH.exists():
        st.error("CNN model file not found.")
        st.stop()

    model = load_model()

except Exception as error:
    st.error(f"Unable to load CNN model: {error}")
    st.stop()


# ==================================================
# PAGE 1: WAFER ANALYSIS
# ==================================================

if page == "Wafer Analysis":

    st.header("Wafer Defect Analysis")

    source = st.radio(
        "Choose input source",
        [
            "Real WM-811K test sample",
            "Upload your own wafer map"
        ],
        horizontal=True
    )

    wafer = None
    ground_truth = None
    sample_name = "Uploaded wafer"

    if source == "Real WM-811K test sample":

        metadata = load_sample_metadata()

        if metadata.empty:
            st.warning(
                "No sample metadata found. "
                "Run python -m src.export_real_samples"
            )
            st.stop()

        sample_options = {
            row["defect_class"]: row["filename"]
            for _, row in metadata.iterrows()
        }

        selected_class = st.selectbox(
            "Select a wafer defect category",
            list(sample_options.keys())
        )

        sample_name = sample_options[selected_class]
        sample_path = SAMPLES_DIR / sample_name

        wafer = np.load(
            sample_path,
            allow_pickle=False
        )

        ground_truth = selected_class

        st.info(
            f"Ground-truth category: {ground_truth}"
        )

    else:

        uploaded_file = st.file_uploader(
            "Upload a 2D NumPy wafer map (.npy)",
            type=["npy"]
        )

        if uploaded_file is not None:
            wafer = np.load(
                uploaded_file,
                allow_pickle=False
            )

    if wafer is not None:

        try:
            wafer = validate_wafer(wafer)

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Wafer Map")

                display_wafer = (
                    wafer.astype(np.uint8) * 127
                )

                st.image(
                    display_wafer,
                    caption=sample_name,
                    clamp=True,
                    width=350
                )

                st.write("Dimensions:", wafer.shape)

            with col2:
                st.subheader("Wafer Information")

                st.metric(
                    "Wafer Height",
                    f"{wafer.shape[0]} pixels"
                )

                st.metric(
                    "Wafer Width",
                    f"{wafer.shape[1]} pixels"
                )

                st.write("Unique pixel values:", np.unique(wafer))

            st.divider()

            if st.button(
                "Analyze Wafer",
                type="primary",
                use_container_width=True
            ):

                prediction, probabilities = predict_wafer(
                    model,
                    wafer
                )

                confidence = float(
                    np.max(probabilities) * 100
                )

                st.header("Prediction Results")

                result_col1, result_col2 = st.columns(2)

                with result_col1:
                    st.metric(
                        "Predicted Defect Class",
                        prediction
                    )

                with result_col2:
                    st.metric(
                        "Prediction Confidence",
                        f"{confidence:.2f}%"
                    )

                if ground_truth is not None:

                    st.subheader("Ground-Truth Comparison")

                    if prediction == ground_truth:
                        st.success(
                            f"Correct prediction! "
                            f"Ground truth: {ground_truth}"
                        )
                    else:
                        st.warning(
                            f"Prediction mismatch. "
                            f"Actual: {ground_truth} | "
                            f"Predicted: {prediction}"
                        )

                st.divider()

                st.subheader("Top 3 Predictions")

                top_indices = np.argsort(
                    probabilities
                )[::-1][:3]

                results = pd.DataFrame({
                    "Defect Class": [
                        CLASSES[i] for i in top_indices
                    ],
                    "Probability (%)": [
                        round(float(probabilities[i] * 100), 2)
                        for i in top_indices
                    ]
                })

                st.dataframe(
                    results,
                    hide_index=True,
                    use_container_width=True
                )

                st.subheader("Class Probability Distribution")

                chart_data = pd.DataFrame({
                    "Defect Class": CLASSES,
                    "Probability": probabilities
                }).set_index("Defect Class")

                st.bar_chart(chart_data)

                st.caption(
                    "Confidence represents the model's predicted "
                    "probability, not a guarantee of correctness."
                )

        except Exception as error:
            st.error(f"Unable to analyze wafer: {error}")


# ==================================================
# PAGE 2: MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.header("CNN Model Performance")

    report = load_evaluation_report()

    if report.empty:
        st.warning(
            "Classification report not found. "
            "Check outputs/reports/."
        )
    else:

        def metric_value(row_name, column):
            if row_name not in report.index:
                return None

            if column not in report.columns:
                return None

            value = report.loc[row_name, column]

            if pd.isna(value):
                return None

            return float(value)

        accuracy = metric_value("accuracy", "f1-score")
        macro_f1 = metric_value("macro avg", "f1-score")
        weighted_f1 = metric_value("weighted avg", "f1-score")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Test Accuracy",
            f"{accuracy * 100:.2f}%" if accuracy is not None else "N/A"
        )

        col2.metric(
            "Macro F1 Score",
            f"{macro_f1:.4f}" if macro_f1 is not None else "N/A"
        )

        col3.metric(
            "Weighted F1 Score",
            f"{weighted_f1:.4f}" if weighted_f1 is not None else "N/A"
        )

        st.subheader("Classification Report")

        st.dataframe(
            report,
            use_container_width=True
        )

    confusion = load_confusion_matrix()

    st.subheader("Confusion Matrix")

    if not confusion.empty:
        st.dataframe(
            confusion,
            use_container_width=True
        )
    else:
        st.info("Confusion matrix file not found.")


# ==================================================
# PAGE 3: ABOUT
# ==================================================

elif page == "About WaferGuard":

    st.header("About the Project")

    st.write("""
    WaferGuard is a machine learning and deep learning project
    designed to identify semiconductor wafer defect patterns.

    The project uses the WM-811K wafer map dataset and a
    Convolutional Neural Network for multi-class classification.
    """)

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - NumPy and Pandas
    - XGBoost
    - TensorFlow / Keras
    - Scikit-learn
    - Streamlit
    - Matplotlib
    """)

    st.subheader("Supported Defect Categories")

    st.write(", ".join(CLASSES))

    st.subheader("Project Workflow")

    st.write("""
    1. Dataset loading and validation
    2. Exploratory data analysis
    3. Data preprocessing
    4. Feature engineering
    5. Traditional machine learning
    6. CNN-based wafer classification
    7. Model evaluation
    8. Interactive Streamlit deployment
    """)

    st.info(
        "WaferGuard is an educational portfolio project. "
        "Its predictions require independent validation before "
        "any industrial use."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "WaferGuard | Semiconductor Wafer Defect Classification "
    "using Machine Learning and Deep Learning"
)
