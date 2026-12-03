# WaferGuard 🔬
### AI-Powered Semiconductor Wafer Defect Classification

WaferGuard is a machine learning and deep learning project that identifies semiconductor wafer defect patterns from wafer maps. It uses the WM-811K dataset, traditional machine learning models, and a Convolutional Neural Network (CNN), with an interactive Streamlit dashboard for predictions.

## Features

- WM-811K dataset loading and validation
- Exploratory data analysis and wafer-map visualization
- Data cleaning and preprocessing
- Wafer-map feature engineering
- Traditional ML model comparison
- CNN-based wafer defect classification
- Classification report and confusion matrix
- Streamlit dashboard for wafer-map analysis
- Prediction comparison against real dataset labels

## Supported Categories

1. Center
2. Donut
3. Edge-Loc
4. Edge-Ring
5. Loc
6. Near-full
7. Random
8. Scratch
9. none (normal wafer)

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- XGBoost
- TensorFlow / Keras
- Matplotlib
- Streamlit

## Project Structure

```text
WaferGuard/
│
├── app.py
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── dataset_audit.py
│   ├── preprocessing.py
│   ├── cnn_data.py
│   ├── cnn_model.py
│   ├── train_cnn.py
│   ├── train_ml.py
│   └── export_real_samples.py
│
├── models/
│   └── waferguard_cnn_final.keras
│
├── outputs/
│   ├── figures/
│   └── reports/
│
└── tests/
```

## Dataset

WaferGuard uses the WM-811K semiconductor wafer map dataset.

The dataset contains wafer maps with normal and defective die patterns. The project uses the official training and test split labels provided in the dataset.

The complete raw dataset is not included in this repository. Download the WM-811K dataset and place `LSWMD.pkl` in:

```text
data/raw/LSWMD.pkl
```

## CNN Model

The CNN accepts a single-channel wafer map with an input shape of:

```text
64 × 64 × 1
```

The preprocessing pipeline uses nearest-neighbor resizing and scales pixel values by dividing by 2.

The model uses convolutional layers, batch normalization, max pooling, global average pooling, dropout, and a softmax output layer for nine-class classification.

## Reported CNN Evaluation

The current CNN evaluation produced the following results:

| Metric | Result |
|---|---:|
| Test accuracy | 69.50% |
| Macro F1-score | 0.5305 |
| Weighted F1-score | 0.6649 |

These are results from the project's capped evaluation sample, not a claim of performance across the entire WM-811K test split. Class imbalance affects the results, so accuracy should be considered alongside per-class precision, recall, and F1-score.

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/gilnapradeep/WaferGuard.git
cd WaferGuard
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard

```bash
streamlit run app.py
```

The dashboard supports real WM-811K test samples and uploaded `.npy` wafer maps.

## Training

To train the CNN after placing the dataset in `data/raw/`:

```bash
python -m src.train_cnn
```

To export representative real test samples:

```bash
python -m src.export_real_samples
```

## Limitations

- The dataset has a highly imbalanced class distribution.
- The dashboard's nine example samples are for demonstration and are not a representative evaluation set.
- Prediction confidence is not a guarantee of prediction correctness.
- The model is an educational portfolio project and has not been validated for industrial semiconductor manufacturing decisions.

## Author

**Gilna Pradeep**

B.Tech Computer Science and Engineering | AI/ML

- GitHub: [gilnapradeep](https://github.com/gilnapradeep)
- LinkedIn: [gilna-pradeep-3785852a4](https://www.linkedin.com/in/gilna-pradeep-3785852a4/)

---

*WaferGuard — Semiconductor wafer defect classification using Machine Learning and Deep Learning.*
