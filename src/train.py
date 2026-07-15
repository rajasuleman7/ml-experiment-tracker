
"""
MLflow experiment tracker -- trains and logs multiple classifiers.

Usage:
    python src/train.py                    # run all models
    python src/train.py --model logistic_regression
    python src/train.py --quick            # reduced grid for fast testing
"""

import os, sys, argparse, json, time
from datetime import datetime

import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              precision_score, recall_score, classification_report)

sys.path.insert(0, os.path.dirname(__file__))
from data   import load_dataset
from models import get_models


EXPERIMENT_NAME = "classification-benchmark"


def compute_metrics(model, X, y):
    preds  = model.predict(X)
    probas = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else preds
    return {
        "accuracy":  round(accuracy_score(y, preds), 4),
        "f1":        round(f1_score(y, preds, zero_division=0), 4),
        "precision": round(precision_score(y, preds, zero_division=0), 4),
        "recall":    round(recall_score(y, preds, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y, probas), 4),
    }


def train_and_log(name, pipeline, param_grid, X_train, X_val, X_test,
                  y_train, y_val, y_test, quick=False):
    """Run GridSearchCV, log everything to MLflow, return run_id and best metrics."""

    if quick:
        # Trim grid to first value per param
        param_grid = {k: v[:1] for k, v in param_grid.items()}

    mlflow.set_experiment(EXPERIMENT_NAME)

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("model_type", name)
        mlflow.set_tag("timestamp",  datetime.now().isoformat())

        # Cross-validation on training set
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipeline, X_train, y_train,
                                    cv=cv, scoring="f1", n_jobs=-1)
        mlflow.log_metric("cv_f1_mean",  round(float(cv_scores.mean()), 4))
        mlflow.log_metric("cv_f1_std",   round(float(cv_scores.std()),  4))

        # Grid search
        gs = GridSearchCV(pipeline, param_grid, cv=cv,
                          scoring="roc_auc", n_jobs=-1, refit=True)
        t0 = time.time()
        gs.fit(X_train, y_train)
        train_time = round(time.time() - t0, 2)

        best_params = gs.best_params_
        mlflow.log_params(best_params)
        mlflow.log_metric("grid_search_best_roc_auc", round(gs.best_score_, 4))
        mlflow.log_metric("train_time_seconds",        train_time)
        mlflow.log_param("n_param_combinations",       len(gs.cv_results_["params"]))

        # Validation metrics
        val_m = compute_metrics(gs.best_estimator_, X_val, y_val)
        for k, v in val_m.items():
            mlflow.log_metric(f"val_{k}", v)

        # Test metrics (final)
        test_m = compute_metrics(gs.best_estimator_, X_test, y_test)
        for k, v in test_m.items():
            mlflow.log_metric(f"test_{k}", v)

        # Log classification report as artifact
        preds = gs.best_estimator_.predict(X_test)
        report = classification_report(y_test, preds)
        report_path = f"/tmp/{name}_report.txt"
        with open(report_path, "w") as fh:
            fh.write(f"Model: {name}\nBest params: {best_params}\n\n{report}")
        mlflow.log_artifact(report_path)

        # Register model
        mlflow.sklearn.log_model(gs.best_estimator_, artifact_path="model",
                                  registered_model_name=f"{EXPERIMENT_NAME}-{name}")

        run_id = run.info.run_id
        print(f"  [{name}] test_f1={test_m['f1']:.4f}  "
              f"roc_auc={test_m['roc_auc']:.4f}  time={train_time}s  "
              f"run_id={run_id[:8]}")

        return run_id, test_m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model",  default=None, help="Run only this model")
    p.add_argument("--quick",  action="store_true", help="Trimmed grid for fast runs")
    p.add_argument("--mlflow-uri", default="mlruns", help="MLflow tracking URI")
    args = p.parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)

    print("=" * 60)
    print("  ML EXPERIMENT TRACKER")
    print("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test = load_dataset()
    print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print(f"  Features: {X_train.shape[1]}  Classes: 2")
    print()

    models = get_models()
    if args.model:
        if args.model not in models:
            print(f"Unknown model: {args.model}. Options: {list(models.keys())}")
            sys.exit(1)
        models = {args.model: models[args.model]}

    results = {}
    for name, (pipeline, param_grid) in models.items():
        print(f"Training: {name}...")
        run_id, metrics = train_and_log(
            name, pipeline, param_grid,
            X_train, X_val, X_test, y_train, y_val, y_test,
            quick=args.quick,
        )
        results[name] = {"run_id": run_id, **metrics}

    # Print benchmark table
    print()
    print("=" * 60)
    print("  BENCHMARK RESULTS")
    print(f"  {'Model':<25} {'F1':>7} {'ROC-AUC':>9} {'Acc':>7}")
    print("  " + "-" * 50)
    best = max(results.items(), key=lambda x: x[1]["f1"])
    for name, m in sorted(results.items(), key=lambda x: x[1]["f1"], reverse=True):
        marker = " <-- best" if name == best[0] else ""
        print(f"  {name:<25} {m['f1']:>7.4f} {m['roc_auc']:>9.4f} "
              f"{m['accuracy']:>7.4f}{marker}")

    print()
    print(f"MLflow UI: mlflow ui --backend-store-uri {args.mlflow_uri}")
    print("Then open http://localhost:5000")

    # Save summary
    os.makedirs("models", exist_ok=True)
    with open("models/experiment_summary.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print("Summary saved to models/experiment_summary.json")


if __name__ == "__main__":
    main()
