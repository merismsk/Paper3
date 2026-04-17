#!/usr/bin/env python3
"""Backfill paper_results_registry entries into MLflow."""
import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--registry-json',
        default='outputs/paper_results_registry.json',
        help='Path to consolidated registry JSON',
    )
    parser.add_argument(
        '--mlflow-tracking-uri',
        default=None,
        help='MLflow tracking URI (default: MLflow env/default)',
    )
    parser.add_argument(
        '--mlflow-experiment',
        default='anc_multimodal_real_data',
        help='MLflow experiment name',
    )
    parser.add_argument(
        '--limit',
        type=int,
        default=0,
        help='Optional max rows to log (0 = all)',
    )
    args = parser.parse_args()

    try:
        import mlflow
    except Exception as exc:
        raise SystemExit(f"MLflow is required. Install with `pip install mlflow`. Error: {exc}")

    registry_path = Path(args.registry_json)
    if not registry_path.exists():
        raise SystemExit(f"Registry file not found: {registry_path}")

    rows = json.loads(registry_path.read_text())
    if args.limit > 0:
        rows = rows[:args.limit]
    if not rows:
        print("No rows found in registry.")
        return

    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)
    mlflow.set_experiment(args.mlflow_experiment)

    logged = 0
    for idx, row in enumerate(rows, 1):
        run_name = f"registry_backfill_{idx:04d}"
        with mlflow.start_run(run_name=run_name):
            for key, value in row.items():
                if isinstance(value, (str, int, float, bool)) and value is not None:
                    if key in {
                        'overall_dl_nr_mean',
                        'overall_fxlms_nr_mean',
                        'hybrid_minus_fxlms_db',
                        'wins_vs_fxlms',
                        'losses_vs_fxlms',
                        'ties_vs_fxlms',
                        'num_train_total',
                        'num_test_per_env',
                        'test_env_count',
                    }:
                        mlflow.log_metric(key, float(value))
                    else:
                        mlflow.log_param(key, value)

            run_path = row.get('run_path')
            if isinstance(run_path, str) and os.path.exists(run_path):
                mlflow.log_artifact(run_path)
        logged += 1

    print(f"Logged {logged} registry rows to MLflow experiment '{args.mlflow_experiment}'.")


if __name__ == '__main__':
    main()
