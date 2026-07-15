# ML Experiment Tracker

An end-to-end machine learning experiment tracking system built with **scikit-learn** and **MLflow**. Trains and compares four classifiers using GridSearchCV, logs every parameter, metric, and artifact to MLflow, and registers the best model to the MLflow Model Registry.

---

## Features

- **4 classifiers benchmarked** — Logistic Regression, Random Forest, Gradient Boosting, SVM
- **GridSearchCV tuning** — exhaustive hyperparameter search with 5-fold stratified CV per model
- **MLflow experiment tracking** — every run logs: parameters, CV F1, val metrics, test metrics, training time, classification report
- **Artifact logging** — per-run classification reports stored as MLflow artifacts
- **Model Registry** — best model per classifier auto-registered with `mlflow.sklearn.log_model`
- **Benchmark comparison** — ranked table of all runs via `compare.py`
- **9 unit tests** — data loading, label validation, reproducibility, model pipeline structure

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| ML Framework | scikit-learn 1.3+ |
| Experiment Tracking | MLflow 2.13+ |
| Dataset | Synthetic (sklearn `make_classification`) |
| Testing | pytest |

---

## Project Structure

```
ml-experiment-tracker/
├── src/
│   ├── data.py       # Synthetic dataset generation and train/val/test split
│   ├── models.py     # Pipeline and param grid definitions for 4 classifiers
│   ├── train.py      # GridSearchCV + MLflow logging + model registration
│   └── compare.py    # Query MLflow and print ranked benchmark table
├── tests/
│   ├── test_data.py    # 5 data tests — shapes, balance, reproducibility
│   └── test_models.py  # 4 model tests — pipelines, predict_proba, param grids
├── data/
│   └── README.md       # Dataset documentation
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/rajasuleman7/ml-experiment-tracker.git
cd ml-experiment-tracker
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Running Experiments

### Train all models

```bash
python src/train.py
```

Trains Logistic Regression, Random Forest, Gradient Boosting, and SVM with full GridSearchCV. Each run is logged to MLflow automatically.

### Quick run (reduced grid, for testing)

```bash
python src/train.py --quick
```

### Train a single model

```bash
python src/train.py --model random_forest
python src/train.py --model gradient_boosting
```

### View results in MLflow UI

```bash
mlflow ui
```

Open **http://localhost:5000** — you'll see all runs, metrics, params, artifacts, and registered models.

### Compare runs from the command line

```bash
python src/compare.py                    # ranked by test F1
python src/compare.py --metric test_roc_auc
```

---

## What Gets Logged Per Run

| Category | Logged Items |
|---|---|
| Parameters | All GridSearchCV best params (e.g. `model__C`, `model__n_estimators`) |
| Parameters | Number of param combinations tried |
| Metrics | CV F1 mean and std |
| Metrics | GridSearchCV best ROC-AUC |
| Metrics | Val: accuracy, F1, precision, recall, ROC-AUC |
| Metrics | Test: accuracy, F1, precision, recall, ROC-AUC |
| Metrics | Training time in seconds |
| Artifacts | Full classification report (per-class precision/recall/F1) |
| Model | Serialised sklearn pipeline |
| Registry | Model version registered under `classification-benchmark-<name>` |

---

## Sample Output

```
============================================================
  ML EXPERIMENT TRACKER
============================================================
  Train: 1360  Val: 240  Test: 400
  Features: 20  Classes: 2

Training: logistic_regression...
  [logistic_regression]  test_f1=0.8947  roc_auc=0.9512  time=1.2s
Training: random_forest...
  [random_forest]        test_f1=0.9102  roc_auc=0.9688  time=8.4s
Training: gradient_boosting...
  [gradient_boosting]    test_f1=0.9187  roc_auc=0.9731  time=14.2s
Training: svm...
  [svm]                  test_f1=0.8912  roc_auc=0.9487  time=2.1s

============================================================
  BENCHMARK RESULTS
  Model                     F1   ROC-AUC     Acc
  --------------------------------------------------
  gradient_boosting     0.9187    0.9731  0.9175 <-- best
  random_forest         0.9102    0.9688  0.9100
  logistic_regression   0.8947    0.9512  0.8950
  svm                   0.8912    0.9487  0.8900
```

---

## Tests

```bash
pytest tests/ -v
```

9 tests covering data splits, label validity, class balance, reproducibility, and pipeline structure.

---

## Key Technical Decisions

**Why MLflow over manual CSV logging?**
MLflow provides a queryable run store, artifact versioning, model registry, and a built-in comparison UI. A CSV of results gives you none of that — you can't diff runs, view artifacts, or serve models from a CSV.

**Why 5-fold StratifiedKFold?**
Stratification preserves the class ratio in each fold, giving reliable CV estimates on binary classification. Unstratified splits can produce folds with skewed class distributions, making CV scores misleadingly optimistic or pessimistic.

**Why log both val and test metrics separately?**
Val metrics guide model selection (GridSearchCV). Test metrics are the final unbiased estimate — logged separately so they're never used during tuning. Conflating them causes data leakage into model selection.

---

## Future Improvements

- Add XGBoost and LightGBM to the benchmark
- Optuna integration for Bayesian hyperparameter search
- SHAP values logged as artifact for feature importance
- Automatic model promotion to `Production` stage based on F1 threshold
- Load custom CSV dataset via `--data` argument
