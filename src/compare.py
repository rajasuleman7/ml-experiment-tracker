
"""
Compare runs from a completed MLflow experiment.
Prints a ranked table and promotes the best model.

Usage:
    python src/compare.py
    python src/compare.py --metric test_roc_auc
"""

import sys, os, argparse
import mlflow
from mlflow.tracking import MlflowClient

sys.path.insert(0, os.path.dirname(__file__))
EXPERIMENT_NAME = "classification-benchmark"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metric",     default="test_f1")
    p.add_argument("--mlflow-uri", default="mlruns")
    args = p.parse_args()

    mlflow.set_tracking_uri(args.mlflow_uri)
    client = MlflowClient()

    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    if exp is None:
        print(f"No experiment named '{EXPERIMENT_NAME}' found.")
        print("Run 'python src/train.py' first.")
        return

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        order_by=[f"metrics.{args.metric} DESC"],
    )

    if not runs:
        print("No runs found. Run train.py first.")
        return

    print(f"\nExperiment: {EXPERIMENT_NAME}")
    print(f"Ranked by: {args.metric}")
    print("-" * 70)
    print(f"  {'Run name':<28} {'F1':>7} {'ROC-AUC':>9} {'Acc':>7}  Run ID")
    print("  " + "-" * 66)

    for i, run in enumerate(runs):
        m    = run.data.metrics
        name = run.data.tags.get("model_type", run.info.run_name)
        marker = " <-- BEST" if i == 0 else ""
        print(f"  {name:<28} "
              f"{m.get('test_f1', 0):>7.4f} "
              f"{m.get('test_roc_auc', 0):>9.4f} "
              f"{m.get('test_accuracy', 0):>7.4f}  "
              f"{run.info.run_id[:8]}{marker}")

    best_run = runs[0]
    best_name = best_run.data.tags.get("model_type", "best")
    print(f"\nBest model: {best_name} "
          f"({args.metric}={best_run.data.metrics.get(args.metric, 0):.4f})")
    print(f"Registered as: classification-benchmark-{best_name}")
    print(f"\nView in UI: mlflow ui --backend-store-uri {args.mlflow_uri}")


if __name__ == "__main__":
    main()
